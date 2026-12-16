"""
eval_trained_attacker.py -- does training on anonymized faces break the settings?
================================================================================
Called by experiments/run_one.sh (method "trained_attacker"). No LLM calls.

Run 2026-12-16-a showed that an attacker who blurs its own gallery photos gains
only ~3 points. Hanisch et al. ask for more: a recognizer TRAINED on faces that
went through the same anonymizer. This script does that for a fixed ArcFace
backbone: for every setting it anonymizes photos of ~1,480 other LFW people,
embeds them, and fits a linear head on those embeddings. The backbone is not
fine-tuned, so this is still not the strongest possible attacker.

Heads, all closed-form (no seeds to pick, no GPU):
    ridge       maps an anonymized embedding to the person's mean clear embedding
    lda_clear   LDA on clear + anonymized embeddings together, clear gallery
    lda_matched the same projection, gallery photo anonymized like the probe
    lda_both    sum of the two LDA scores
The head and its hyper-parameters are chosen on 200 validation people taken out
of the training people, then refitted on all of them. The 100 test people are
the ones every search is scored on; neither they nor the 100 held-out people of
eval_heldout.py are in the training set. Probes are aligned on re-detected
landmarks, as for the attacker used in the searches.

Scored: the 18 audit settings, clear faces, and the best configuration of every
search in --runs (picked on the tuning score). Repeat r takes every --parts-th setting.

Usage:
    python scripts/eval_trained_attacker.py --lfw /tmp/dl/lfw-funneled.tgz --part 0 --parts 10 \
        --runs results/2026-12-16-a --reid-gallery data/reid_gallery \
        --exclude data/reid_gallery_heldout --reid-scale 1.0 --out out.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RIDGE = [("ridge", lam) for lam in (0.01, 0.1, 1.0, 10.0)]
LDA = [(f"lda_{g}", (dim, gam)) for g in ("clear", "matched", "both")
       for dim in (64, 128, 256) for gam in (0.1, 1.0, 10.0)]
CANDIDATES = [("raw_clear", None), ("raw_matched", None)] + RIDGE + LDA


def _unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10)


# -- heads: pure numpy on embeddings, unit-tested without any model ----------
def fit(name, hp, anon, clear, ids):
    """Returns score(probe_anon, gallery_clear, gallery_anon) -> similarity matrix."""
    if name == "raw_clear":
        return lambda p, gc, ga: p @ gc.T
    if name == "raw_matched":
        return lambda p, gc, ga: p @ ga.T
    ma, mc = anon.mean(0), clear.mean(0)
    A, C = anon - ma, clear - mc
    _, idx = np.unique(ids, return_inverse=True)
    n = np.bincount(idx).astype(float)
    d = A.shape[1]

    def id_mean(X):
        M = np.zeros((len(n), d))
        np.add.at(M, idx, X)
        return M / n[:, None]

    if name == "ridge":
        S = A.T @ A
        W = np.linalg.solve(S + hp * np.trace(S) / d * np.eye(d), A.T @ id_mean(C)[idx])
        return lambda p, gc, ga: _unit((p - ma) @ W) @ _unit(gc - mc).T

    from scipy.linalg import eigh
    dim, gam = hp
    M = (id_mean(A) + id_mean(C)) / 2
    R = np.concatenate([A - M[idx], C - M[idx]])
    Sw = R.T @ R / len(R)
    B = M * np.sqrt(n / n.sum())[:, None]
    Sb = B.T @ B
    _, V = eigh(Sb, Sw + gam * np.trace(Sw) / d * np.eye(d), subset_by_index=[d - min(dim, d), d - 1])
    clear_s = lambda p, gc, ga: _unit((p - ma) @ V) @ _unit((gc - mc) @ V).T     # noqa: E731
    match_s = lambda p, gc, ga: _unit((p - ma) @ V) @ _unit((ga - ma) @ V).T     # noqa: E731
    return {"lda_clear": clear_s, "lda_matched": match_s,
            "lda_both": lambda p, gc, ga: clear_s(p, gc, ga) + match_s(p, gc, ga)}[name]


def top1(score, anon, clear, ids, splits) -> list:
    """Closed-set top-1 per split (g = gallery index per identity, p = probe indices)."""
    return [float((ids[g][score(anon[p], clear[g], anon[g]).argmax(1)] == ids[p]).mean()) for g, p in splits]


def make_splits(ids, k=3, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        g = np.array([rng.choice(np.where(ids == u)[0]) for u in np.unique(ids)])
        out.append((g, np.setdiff1d(np.arange(len(ids)), g)))
    return out


def train_and_test(anon, clear, ids, t_anon, t_clear, t_ids, t_splits, n_val=200, seed=0) -> dict:
    """Pick head + hyper-parameters on validation people, refit on everyone, score the test people once."""
    assert not set(ids) & set(t_ids), "training and test people overlap"
    people = np.unique(ids)
    val = np.random.default_rng(seed).permutation(people)[:min(n_val, len(people) // 4)]
    v = np.isin(ids, val)
    v_splits = make_splits(ids[v], seed=seed)
    val_acc = {}
    for name, hp in CANDIDATES:
        s = fit(name, hp, anon[~v], clear[~v], ids[~v])
        val_acc[name, hp] = float(np.mean(top1(s, anon[v], clear[v], ids[v], v_splits)))
    out = {"n_train_people": int(len(people)), "n_train_photos": int(len(ids)), "n_val_people": int(len(val)),
           "heads": {}}
    for fam in dict.fromkeys(n for n, _ in CANDIDATES):
        (name, hp), va = max(((k, a) for k, a in val_acc.items() if k[0] == fam), key=lambda t: t[1])
        a = top1(fit(name, hp, anon, clear, ids), t_anon, t_clear, t_ids, t_splits)
        out["heads"][fam] = {"hp": hp, "val": va, "mean": float(np.mean(a)), "std": float(np.std(a)), "splits": a}
    out["chosen"] = max(out["heads"], key=lambda f: out["heads"][f]["val"])   # validation only, never test
    out["trained"] = out["heads"][out["chosen"]]["mean"]
    return out


# -- data --------------------------------------------------------------------
def build_train_gallery(lfw: Path, out: Path, exclude: set, min_photos=2, cap=5) -> int:
    """LFW people with >= min_photos photos who are not in `exclude`, first `cap` photos each."""
    from prepare_lfw_gallery import find_people_root

    tmp = None
    if lfw.is_file():
        tmp = Path(tempfile.mkdtemp())
        with tarfile.open(lfw) as t:
            t.extractall(tmp)
        lfw = tmp
    n = 0
    for p in sorted(find_people_root(lfw).iterdir()):
        imgs = sorted(p.glob("*.jpg")) if p.is_dir() else []
        if p.name in exclude or len(imgs) < min_photos:
            continue
        (out / p.name).mkdir(parents=True)
        for img in imgs[:cap]:
            shutil.copy(img, out / p.name / img.name)
        n += 1
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    return n


def embed_anon(reid, spec):
    """(embeddings of every item anonymized with spec, aligned on re-detected landmarks; utility)."""
    from privacy_pipeline.attacks.reid_eval import _iou

    crops, found = [], 0
    for _, frame, box, _ in reid.items:
        a = reid.anonymize(frame, box, spec)
        d = reid._detect(a)
        found += d is not None and _iou(d[0], box) >= 0.5
        crops.append(reid._align(a, d[1]) if d is not None else reid._crop(a, box))
    return reid._embed(crops).astype(np.float64), found / len(reid.items)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw", type=Path, required=True, help="LFW .tgz or extracted folder")
    ap.add_argument("--reid-gallery", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, nargs="*", default=[], help="other galleries whose people must not be trained on")
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--parts", type=int, default=10)
    ap.add_argument("--max-minutes", type=float, default=150, help="stop before the job limit; what is done is saved")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()

    from eval_attackers import privacy, settings
    from privacy_pipeline.attacks.reid_eval import ReIDEvaluator

    class TrainSet(ReIDEvaluator):
        def evaluate(self, spec):          # the constructor's clear-face attack is not needed here
            return {"attack_acc": float("nan")}

    excluded = set()
    for g in [args.reid_gallery, *args.exclude]:
        names = {p.name for p in g.iterdir() if p.is_dir()}
        assert names, f"no people under {g}"
        excluded |= names
    train_dir = Path(tempfile.mkdtemp()) / "train"
    n = build_train_gallery(args.lfw, train_dir, excluded)
    print(f"{n} training people ({len(excluded)} excluded)", flush=True)
    yunet = REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
    test = ReIDEvaluator(args.reid_gallery, yunet, scale=args.reid_scale, oracle=False)
    train = TrainSet(train_dir, yunet, scale=args.reid_scale, oracle=False)
    keep = np.isin(train.ids, [u for u, c in zip(*np.unique(train.ids, return_counts=True)) if c >= 2])
    print(f"{int(keep.sum())} training photos, {time.time() - t0:.0f}s", flush=True)

    todo = settings(args.runs, args.reid_scale)
    res = {"method": "trained_attacker", "reid_scale": args.reid_scale, "part": args.part, "parts": args.parts,
           "n_settings_total": len(todo), "n_faces": len(test.items), "n_identities": len(test.uniq),
           "chance": test.chance, "clear_acc": test.upper_bound, "complete": False, "results": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mine = todo[args.part::args.parts]
    for spec, searches in mine:
        if (time.time() - t0) / 60 > args.max_minutes:
            print("time limit, stopping", flush=True)
            break
        a_tr, _ = embed_anon(train, spec)
        a_te, util = embed_anon(test, spec)
        r = train_and_test(a_tr[keep], train._gallery_emb[keep].astype(np.float64), train.ids[keep],
                           a_te, test._gallery_emb.astype(np.float64), test.ids, test._splits)
        r.update(spec=asdict(spec), key=spec.key, utility=util)
        for s in searches:
            s["privacy"] = {k: privacy(a, s["recall"], test.upper_bound, test.chance)
                            for k, a in (("raw_clear", r["heads"]["raw_clear"]["mean"]), ("trained", r["trained"]))}
        r["searches"] = searches
        res["results"].append(r)
        res["complete"] = len(res["results"]) == len(mine)
        args.out.write_text(json.dumps(res, indent=2, default=str))
        print(f"{spec.key}: utility {util:.3f} chosen={r['chosen']} " +
              " ".join(f"{k}={h['mean']:.3f}" for k, h in r["heads"].items()) + f" [{time.time() - t0:.0f}s]", flush=True)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
