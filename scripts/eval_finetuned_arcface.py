"""
eval_finetuned_arcface.py -- the strongest recognizer, fine-tuned on anonymized faces (mock review 3, P2')
==========================================================================================================
Called by experiments/run_one.sh (method "finetuned_arcface", run 2026-12-29-a). No LLM calls.

Run 25-b fine-tuned FaceNet and found it 1.3 to 5.4 times as strong as its own linear head. The paper's headline
rates come from a linear head on frozen ArcFace (buffalo_l, w600k_r50), which ships only as ONNX. This converts that
ONNX file to PyTorch with onnx2torch (Apache 2.0; checked against onnxruntime in every job) and repeats 25-b's design
on it, unchanged except for the network:

  people     every LFW person with >= 2 photos and a face found in both, first two photos, the folds of
             eval_scaled.py (rng 0), as 21-b, 23-a and 25-b.
  network    the converted ArcFace graph is cut after its 21st residual addition (the end of the third stage):
             the stem up to there stays frozen and its output is cached once (both flips); the fourth stage, the
             output batch norm, the 25088 -> 512 projection and the feature batch norm are trained (about 60 % of
             the parameters; recorded as trainable_share).
  training   for fold k, CosFace head (s 30, m 0.2) over the training people, Adam 1e-4 network / 1e-2 head,
             batch 64, 15 epochs, random horizontal flip, on their anonymized AND clear photos (as 25-b).
  test       the other fold. Probe: anonymized photo p; gallery photo 1 - p clear (ft_clear), anonymized like the
             probe (ft_matched) or the normalized mean of both (ft_both, registered).
  baseline   the frozen ArcFace embeddings of the same crops (the converted network before training) with the LDA
             head of eval_scaled.py ("trained"), i.e. the linear-head attacker of 21-b, on the same people.
One setting per job: repeat r scores --settings[r]. Hits are stored per person as in eval_scaled.py.

Two CPU details, both logged: about 30,000 weights of the ONNX file are float32 denormals, which make PyTorch's
convolution backward pass many times slower; they are set to zero (the embeddings change by < 1e-5, asserted against
onnxruntime); and flush-denormal mode is switched on, with PyTorch's worker threads started under it, only after the
last onnxruntime session was created, because creating one switches the mode off; without this a training step was
5-6 times slower in tests.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_finetuned_attacker import SETTINGS, embed_top, finetune, ft_hits, parse_key, stem_feats  # noqa: E402

CUT_ADD = 21          # iresnet50: 3 + 4 + 14 residual blocks before the fourth stage


def zero_denormals(module) -> int:
    """Set float32 denormals in parameters and buffers to 0 (in place); returns how many. Tests the bit pattern
    (zero exponent, non-zero mantissa), so it also works while flush-denormal mode makes them compare equal to 0."""
    import torch

    n = 0
    with torch.no_grad():
        for t in list(module.parameters()) + list(module.buffers()):
            if t.dtype == torch.float32:
                b = t.view(torch.int32)
                m = ((b & 0x7F800000) == 0) & ((b & 0x007FFFFF) != 0)
                n += int(m.sum())
                t[m] = 0
    return n


def load_arcface_torch(path):
    """The ONNX recognizer as a torch.fx GraphModule in eval mode, denormals zeroed. Returns (module, n_zeroed)."""
    import onnx
    from onnx2torch import convert

    gm = convert(onnx.load(str(path))).eval()
    return gm, zero_denormals(gm)


def _is_add(module) -> bool:
    """An onnx2torch module for an ONNX Add node (OnnxBinaryMathOperation wrapping torch.add)."""
    import torch

    return type(module).__name__ == "OnnxBinaryMathOperation" and getattr(module, "math_op_function", None) is torch.add


class ArcSplit:
    """A converted ONNX recognizer cut after its `cut_add`-th Add node: frozen(x) runs the part up to and including it
    (no gradients), top(z) the rest to a unit embedding. Same interface as eval_finetuned_attacker.Split."""

    def __init__(self, gm, cut_add: int = CUT_ADD):
        import torch
        import torch.fx as fx

        self.torch, self.net = torch, gm
        nodes = list(gm.graph.nodes)
        adds = [n for n in nodes if n.op == "call_module" and _is_add(gm.get_submodule(n.target))]
        if len(adds) < cut_add:
            raise ValueError(f"graph has {len(adds)} Add nodes, cannot cut after number {cut_add}")
        cut = adds[cut_add - 1]
        ci = nodes.index(cut)
        out = next(n for n in nodes if n.op == "output").args[0]
        live = set()                                                        # nodes that depend on the input image
        for n in nodes:
            if n.op == "placeholder" or any(a in live for a in n.all_input_nodes):
                live.add(n)
        for n in nodes[ci + 1:]:
            bad = [a for a in n.all_input_nodes if a in live and a is not cut and nodes.index(a) < ci]
            if bad:
                raise ValueError(f"cannot cut after {cut.name}: {n.name} also uses {bad[0].name}")

        def sub(first, last, inp=None):
            G, env = fx.Graph(), {}
            if inp is not None:
                env[inp] = G.placeholder("z")
            for i, n in enumerate(nodes):
                if n.op == "output":
                    continue
                if n.op == "placeholder":
                    if inp is None:
                        env[n] = G.placeholder(n.name)
                    continue
                if (n not in live and i < first) or first <= i <= last:        # constants, then the range
                    env[n] = G.node_copy(n, lambda m: env[m])
            G.output(env[nodes[last]])
            m = fx.GraphModule(gm, G)
            m.graph.eliminate_dead_code()
            m.recompile()
            return m

        self.f0, self.f1 = sub(0, ci), sub(ci + 1, nodes.index(out), inp=cut)
        for p in self.f0.parameters():
            p.requires_grad_(False)
        self.f0.eval()
        self.f1.eval()

    def frozen(self, x):
        with self.torch.no_grad():
            return self.f0(x)

    def top(self, z):
        return self.torch.nn.functional.normalize(self.f1(z), dim=1)

    def trainable(self):
        return list(self.f1.parameters())

    def set_train(self, on: bool):
        self.f1.train(on)

    def share(self) -> float:
        return sum(p.numel() for p in self.trainable()) / sum(p.numel() for p in self.net.parameters())


def onnx_embed(path, crops) -> np.ndarray:
    """Unit embeddings of `crops` from onnxruntime (one image per call, as the file's batch size is 1). Call this
    BEFORE any PyTorch computation: creating the session turns flush-denormal mode off on this thread, and threads
    PyTorch starts later inherit that (see ftz_warmup)."""
    import onnxruntime as ort

    import recognizers as rec

    x = np.stack([rec.pre_arcface(c) for c in crops]).astype(np.float32)
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    key = s.get_inputs()[0].name
    a = np.concatenate([s.run(None, {key: x[i:i + 1]})[0] for i in range(len(x))])
    del s
    gc.collect()
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def ftz_warmup(torch) -> None:
    """Flush-denormal mode on, then a small parallel convolution so PyTorch's worker threads start (and inherit the
    mode) now. Without this a training step was 5-6 times slower in tests."""
    torch.set_flush_denormal(True)
    with torch.no_grad():
        torch.nn.functional.conv2d(torch.ones(8, 64, 28, 28), torch.ones(64, 64, 3, 3), padding=1)


def torch_embed(split, crops) -> np.ndarray:
    import recognizers as rec

    x = np.stack([rec.pre_arcface(c) for c in crops]).astype(np.float32)
    with split.torch.no_grad():
        return split.top(split.frozen(split.torch.from_numpy(x))).numpy()


def check_against_onnx(split, path, crops) -> float:
    """Max abs difference between unit embeddings of the torch split and onnxruntime on `crops` (tests only; main()
    calls onnx_embed first and torch_embed after ftz_warmup)."""
    a = onnx_embed(path, crops)
    return float(np.abs(a - torch_embed(split, crops)).max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw", type=Path, required=True)
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--part", type=int, required=True, help="index into --settings")
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    ap.add_argument("--cut-add", type=int, default=CUT_ADD)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--max-people", type=int, default=None, help="smoke tests only")
    ap.add_argument("--max-minutes", type=float, default=165)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    if args.part >= len(args.settings):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"method": "finetuned_arcface", "part": args.part, "complete": True, "results": []}))
        return

    import torch

    import recognizers as rec
    from eval_scaled import pack, score
    from eval_trained_attacker import build_train_gallery
    from privacy_pipeline.attacks.reid_eval import DEFAULT_ARCFACE, ReIDEvaluator, _iou

    import extra_anonymizers as xa
    from eval_restorer import h264

    class Faces(ReIDEvaluator):
        def anonymize(self, frame, box, spec):
            return xa.anonymize(frame, box, spec) if isinstance(spec, xa.ExtraSpec) else super().anonymize(frame, box, spec)

        def evaluate(self, spec):
            return {"attack_acc": float("nan")}

        def _embed(self, crops, batch=32):
            self.clear_crops = crops
            return np.zeros((len(crops), 1))

    folder = Path(tempfile.mkdtemp()) / "all"
    n = build_train_gallery(args.lfw, folder, set(), min_photos=2, cap=2)
    faces = Faces(folder, REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx",
                  scale=args.reid_scale, max_identities=args.max_people, oracle=False)
    if hasattr(faces, "_emb"):                                              # the evaluator's ArcFace session: not used here
        del faces._emb
        gc.collect()
    people = np.array([u for u in faces.uniq if (faces.ids == u).sum() == 2])
    order = np.array([np.where(faces.ids == u)[0] for u in people]).T      # (2, people)
    folds = np.random.default_rng(0).permutation(len(people)) % 2          # as eval_scaled.py
    print(f"{n} people, {len(people)} with a face found in both photos, {time.time() - t0:.0f}s", flush=True)

    key, _, opt = args.settings[args.part].partition("@")      # "@box": as in eval_restorer.py (run 2026-12-30-b)
    restored = opt.endswith("restored")                         # "@box@restored": the crops pass the restorer of eval_restorer.py first (run 2027-01-01-b)
    opt = opt.removesuffix("restored").removesuffix("@")
    on_box = opt.endswith("box")                                # "@h33@box": both (run 2026-12-30-i)
    opt = opt.removesuffix("box").removesuffix("@")
    assert opt in ("", "v2", "v3", "h23", "h33") and not (on_box and opt[:1] == "v")      # "@v2": a square of 2 x the face width around the box instead of the aligned crop (run 2026-12-30-c)
    assert opt[:1] != "v" or args.reid_scale == 1.0             # the clear view is cut from the same frame
    spec, crf = parse_key(key), int(opt[1:]) if opt[:1] == "h" else 0      # "@h33": H.264 as in eval_restorer.py (run 2026-12-30-h)
    crops, found = [], np.zeros(len(faces.items), bool)
    for i, (_, frame, box, _) in enumerate(faces.items):
        a = h264(faces.anonymize(frame, box, spec), crf)
        d = faces._detect(a)
        found[i] = d is not None and _iou(d[0], box) >= 0.5
        crops.append(faces._align(a, d[1]) if d is not None else faces._align(a, xa.box_landmarks(box)) if on_box else faces._crop(a, box))
    clear_crops = faces.clear_crops
    if opt[:1] == "v":
        crops = [xa.view(faces.anonymize(f, b, spec), b, float(opt[1:]), 112) for _, f, b, _ in faces.items]
        clear_crops = [xa.view(f, b, float(opt[1:]), 112) for _, f, b, _ in faces.items]
    restorer_info = None
    if restored:
        import eval_restorer as er
        singles = Path(tempfile.mkdtemp()) / "one"                          # people with a single photo: never a probe or a gallery entry
        build_train_gallery(args.lfw, singles, {p.name for p in folder.iterdir()}, min_photos=1, cap=1)
        P = []
        for f in sorted(singles.glob("*/*.jpg")):
            v = er.pair(faces, cv2.imread(str(f)), args.reid_scale, spec, _iou, on_box=on_box)
            if v:
                P.append(v[:2])
        net, restorer_info = er.train(np.stack([p[0] for p in P]), np.stack([p[1] for p in P]), log=lambda s: print(s, flush=True), budget=7200)
        crops = list(er.restore(net, crops))
        print(f"restored with a network trained on {len(P)} photos [{time.time() - t0:.0f}s]", flush=True)
    print(f"{spec.key}: anonymized, utility {found[order].mean():.3f} [{time.time() - t0:.0f}s]", flush=True)

    ref = onnx_embed(DEFAULT_ARCFACE, clear_crops[:16])                    # all onnxruntime work ends here
    ftz_warmup(torch)
    gm, n_zeroed = load_arcface_torch(DEFAULT_ARCFACE)
    split = ArcSplit(gm, args.cut_add)
    diff = float(np.abs(ref - torch_embed(split, clear_crops[:16])).max())
    assert diff < 1e-3, f"converted ArcFace differs from onnxruntime by {diff}"
    share = split.share()
    print(f"  converted ArcFace: {n_zeroed} denormal weights zeroed, max diff to onnxruntime {diff:.2e}, "
          f"trainable share {share:.3f}", flush=True)

    pre = rec.pre_arcface
    fa = stem_feats(split, [crops[j] for j in order.ravel()], pre=pre)     # photo-major: (2 * people, 2 flips, C, H, W)
    fa = fa.reshape(2, len(people), *fa.shape[1:])
    fc = stem_feats(split, [clear_crops[j] for j in order.ravel()], pre=pre).reshape(fa.shape)
    print(f"  stem features {fa.shape} float16 [{time.time() - t0:.0f}s]", flush=True)

    # baseline on the same people and crops: frozen ArcFace + the LDA head of eval_scaled.py
    ea0 = np.stack([embed_top(split, fa[g, :, 0]) for g in (0, 1)])
    ec0 = np.stack([embed_top(split, fc[g, :, 0]) for g in (0, 1)])
    base = score(ea0, ec0, people, folds)
    print("  frozen ArcFace: " + " ".join(f"{k}={v['acc']:.3f}" for k, v in base.items()) + f" [{time.time() - t0:.0f}s]", flush=True)
    init_state = {k: v.clone() for k, v in split.net.state_dict().items()}

    out = {k: np.zeros((2, len(people)), bool) for k in ("ft_clear", "ft_matched", "ft_both")}
    train_info = []
    for k in (0, 1):
        split.net.load_state_dict(init_state)
        test, train = folds == k, folds != k
        idx = np.where(train)[0]
        lab = np.arange(len(idx))                                           # 0..K-1
        X = np.concatenate([fa[0, idx], fa[1, idx], fc[0, idx], fc[1, idx]])
        y = np.tile(lab, 4)
        left = args.max_minutes * 60 - (time.time() - t0)
        budget = left * (0.45 if k == 0 else 0.9)                          # keep time for fold 1 and scoring
        torch.set_flush_denormal(True)
        print(f"fold {k}: training on {len(idx)} people, {len(y)} photos", flush=True)
        info = finetune(split, X, y, epochs=args.epochs, time_left=budget, log=lambda s: print(s, flush=True))
        ea = np.stack([embed_top(split, fa[g, :, 0]) for g in (0, 1)])
        ec = np.stack([embed_top(split, fc[g, :, 0]) for g in (0, 1)])
        for name, h in ft_hits(ea, ec, people, test).items():
            out[name][:, test] = h
        train_info.append(info)
        print(f"  fold {k}: " + " ".join(f"{nm}={out[nm][:, test].mean():.3f}" for nm in out) + f" [{time.time() - t0:.0f}s]", flush=True)

    res = {"method": "finetuned_arcface", "reid_scale": args.reid_scale, "part": args.part, "setting": spec.key,
           "spec": asdict(spec), "n_people": len(people), "n_people_found": n, "median_face_px": faces.face_px,
           "folds": folds.tolist(), "cut_add": args.cut_add, "trainable_share": share, "denormals_zeroed": n_zeroed,
           "onnx_max_diff": diff, "train": train_info,
           "utility": float(found[order].mean()), "found": [pack(found[order[0]]), pack(found[order[1]])],
           "on_box": on_box, "restored": restored, "restorer_train": restorer_info, "h264": crf, "view": opt if opt[:1] == "v" else "", "frozen_arcface": base,
           "finetuned": {k: {"acc": float(v.mean()), "hits": [pack(v[0]), pack(v[1])]} for k, v in out.items()},
           "complete": all(t["epochs_run"] == t["epochs_planned"] for t in train_info),
           "minutes": (time.time() - t0) / 60}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, default=str))
    print(f"{spec.key}: " + " ".join(f"{k}={v['acc']:.3f}" for k, v in res["finetuned"].items())
          + f" (frozen LDA {base['trained']['acc']:.3f}) [{res['minutes']:.0f} min]\nsaved {args.out}")


if __name__ == "__main__":
    main()
