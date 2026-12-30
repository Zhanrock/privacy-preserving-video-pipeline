"""
eval_chokepoint.py -- do the audit and the tuned settings look the same on surveillance video?
==============================================================================================
Called by experiments/run_one.sh (method "chokepoint"). No LLM calls.

ChokePoint (Wong et al., CVPR Workshops 2011; CC BY-NC 4.0, Zenodo 815657): people walking through a portal, three
cameras, grey 96x96 face crops from real video, and one high-resolution colour still per person. This is the threat
model's situation: the attacker holds a good photo and sees poor video frames.
  probes    FRAMES frames, evenly spaced, of every track (person x camera x session) of portal P1E
  gallery   the neutral still of every portal person, plus LFW people as distractors
  attackers raw_clear, raw_matched, raw_clear_half, trained: as in eval_scaled.py. The trained head is fitted on one half
            of the LFW people, the other half are the distractors, both ways round. No portal person is in training.
  units     "frame": every probe on its own. "track": mean embedding of the track's probes, an attacker that links frames.
LFW photos are turned grey and scaled to the probes' median face width, because the attacker knows the camera.
Crops are padded by replicating the border, so that padding and detector have room around the face.
--reid-scale 1 keeps the native face size; 0.3 scales the probes to TARGET_SMALL px, the paper's small size.
Only hits by person index are stored: no names, images or embeddings.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import recognizers as rec  # noqa: E402
from eval_scaled import HEAD, pack  # noqa: E402
from eval_trained_attacker import build_train_gallery, fit  # noqa: E402

FRAMES = 3
BORDER = 48
TARGET_SMALL = 29.0


def grey(im):
    return cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10)


def pick(names, k=FRAMES):
    """k evenly spaced entries of a sorted track, without its first and last frames."""
    names = sorted(names)
    return [names[int((i + 1) * len(names) / (k + 1))] for i in range(min(k, len(names)))]


def read_tracks(archive: Path):
    """{(sequence, person): [grey BGR crops]} from <sequence>/<person>/<frame>.pgm."""
    out = {}
    with tarfile.open(archive) as t:
        members = defaultdict(list)
        for m in t:
            p = PurePosixPath(m.name)
            if m.isfile() and p.suffix == ".pgm" and len(p.parts) >= 3:
                members[p.parts[-3], p.parts[-2]].append((p.name, m))
        want = {m.name: (key, i) for key, v in members.items() for i, (_, m) in enumerate(pick(v, FRAMES))}
    with tarfile.open(archive) as t:                         # second pass in archive order: xz cannot seek cheaply
        got = defaultdict(dict)
        for m in t:
            if m.name in want:
                key, i = want[m.name]
                im = cv2.imdecode(np.frombuffer(t.extractfile(m).read(), np.uint8), cv2.IMREAD_COLOR)
                if im is not None:
                    got[key][i] = im
    for key, v in got.items():
        out[key] = [v[i] for i in sorted(v)]
    return out


def read_stills(archive: Path):
    """{person "0001": neutral photo, at most 1000 px wide}."""
    out = {}
    with tarfile.open(archive) as t:
        for m in t:
            p = PurePosixPath(m.name)
            if m.isfile() and p.parts[-2:-1] == ("Neutral",) and p.stem.upper().startswith("ID"):
                im = cv2.imdecode(np.frombuffer(t.extractfile(m).read(), np.uint8), cv2.IMREAD_COLOR)
                if im is not None:
                    f = min(1.0, 1000 / im.shape[1])
                    out[p.stem[2:]] = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return out


def score(probe, probe_person, tracks, still_c, still_a, lfw_c, lfw_a, folds) -> dict:
    """probe (n, d) anonymized probes with person index and track index; still_* (portal people, d) clear and anonymized
    reference photos; lfw_* (2 photos, people, d). Unit rows. {unit: {attacker: {"acc", "hits"}}}, hits averaged over
    the two folds where the attacker depends on them."""
    n_t = tracks.max() + 1
    M = np.zeros((n_t, probe.shape[1]))
    np.add.at(M, tracks, probe)
    t_person = np.zeros(n_t, int)
    t_person[tracks] = probe_person
    out = {}
    for name, X, who in (("frame", probe, probe_person), ("track", unit(M), t_person)):
        r = {"raw_clear": [X @ np.concatenate([still_c, lfw_c[0]]).T],
             "raw_matched": [X @ np.concatenate([still_a, lfw_a[0]]).T], "raw_clear_half": [], "trained": []}
        for k in (0, 1):
            d, tr = folds == k, folds != k
            gc, ga = np.concatenate([still_c, lfw_c[0][d]]), np.concatenate([still_a, lfw_a[0][d]])
            r["raw_clear_half"].append(X @ gc.T)
            head = fit(*HEAD, np.concatenate(lfw_a[:, tr]), np.concatenate(lfw_c[:, tr]), np.tile(np.arange(tr.sum()), 2))
            r["trained"].append(head(X, gc, ga))
        out[name] = {}
        for a, sims in r.items():
            h = [s.argmax(1) == who for s in sims]           # portal people are the first rows of every gallery
            out[name][a] = {"acc": float(np.mean(h)), "hits": [pack(x) for x in h]}
    return out


def extra_settings(k: int, seed: int, have: set) -> list:
    """k distinct random anonymization settings (method, strength, mode, padding) drawn with search_space.sample, skipping keys
    already in `have`; the detector part of a draw is ignored, because probes are found by the fixed YuNet detector."""
    import random

    import search_space as ss
    import textgrad_pipeline_v2 as tgp
    from privacy_pipeline.attacks.reid_eval import AnonSpec

    rng, out, seen, tries = random.Random(seed), [], set(have), 0
    while len(out) < k and tries < 50 * max(k, 1):
        tries += 1
        d = tgp.parse_config_to_detector_spec(ss.text(ss.sample(rng)))
        s = AnonSpec(d["blur_method"], d["blur_strength"], d["blur_mode"], d["padding"])
        if s.key in seen:
            continue
        seen.add(s.key)
        out.append((s, [{"run": "random_candidates", "seed": seed, "i": len(out)}]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", type=Path, required=True)
    ap.add_argument("--stills", type=Path, required=True)
    ap.add_argument("--lfw", type=Path, required=True)
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--runs", type=Path, nargs="+", default=[])
    ap.add_argument("--grid", action="store_true",
                    help="score eval_scaled.strength_grid() instead of the settings of --runs (2026-12-24-a)")
    ap.add_argument("--opacity", action="store_true", help="score extra_anonymizers.opacity_grid() (2026-12-29-d)")
    ap.add_argument("--restore", nargs="+", default=None, help="setting keys: also score a restoring attacker (eval_restorer.py) trained on grey, probe-sized photos of the one-photo LFW people (2026-12-29-f)")
    ap.add_argument("--box-align", action="store_true", help="where no face is found, align on the landmarks of an average face in the box (2026-12-30-b)")
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--parts", type=int, default=10)
    ap.add_argument("--recognizers", nargs="+", default=list(rec.NAMES))
    ap.add_argument("--max-minutes", type=float, default=150)
    ap.add_argument("--extra", type=int, default=0,
                    help="add this many random anonymization settings from search_space.sample (2026-12-20-b, split-half tuning)")
    ap.add_argument("--extra-seed", type=int, default=2020)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if bool(args.runs) + args.grid + args.opacity + bool(args.restore) != 1:
        ap.error("give exactly one of --runs, --grid, --opacity, --restore")
    t0 = time.time()

    import extra_anonymizers as xa
    from eval_attackers import settings
    from privacy_pipeline.attacks.reid_eval import AnonSpec, ReIDEvaluator, _iou

    class Tools(ReIDEvaluator):                              # detection, alignment and anonymization only
        def __init__(self):
            self._det = cv2.FaceDetectorYN.create(str(REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "",
                                                  (320, 320), score_threshold=0.45, nms_threshold=0.3)

        def anonymize(self, frame, box, spec):
            return xa.anonymize(frame, box, spec) if isinstance(spec, xa.ExtraSpec) else super().anonymize(frame, box, spec)

    T = Tools()

    def prepare(im, width=None):
        """(frame, box) with a detected face, scaled to a face width if one is given; None if no face is found."""
        d = T._detect(im)
        if d is None:
            return None
        if width:
            f = width / d[0][2]
            im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
            d = T._detect(im)
        return d and (im, d[0], d[1])

    # probes
    raw = read_tracks(args.faces)
    stills = read_stills(args.stills)
    padded = {k: [cv2.copyMakeBorder(x, *[BORDER] * 4, cv2.BORDER_REPLICATE) for x in v] for k, v in raw.items()}
    native = [d[0][2] for v in padded.values() for x in v for d in [T._detect(x)] if d is not None]
    native_px = float(np.median(native))
    factor = 1.0 if args.reid_scale == 1.0 else TARGET_SMALL / native_px
    refs = {p: prepare(im) for p, im in stills.items()}
    people = sorted({p for _, p in raw if refs.get(p)})
    no_still = sorted({p for _, p in raw} - set(people))
    items, who, track, lost = [], [], [], 0
    for key in sorted(padded):
        if key[1] not in people:
            continue
        t_id = len(set(track))
        for x in padded[key]:
            x = x if factor == 1.0 else cv2.resize(x, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
            d = T._detect(x)
            if d is None:
                lost += 1
                continue
            items.append((x, d[0]))
            who.append(people.index(key[1]))
            track.append(t_id)
    who, track = np.array(who), np.array(track)
    px = float(np.median([b[2] for _, b in items]))
    print(f"{len(raw)} tracks, {len(people)} people with a still ({len(no_still)} without), {len(items)} probes, {lost} without a "
          f"detected face, face {native_px:.0f} px native, {px:.0f} px used, {time.time() - t0:.0f}s", flush=True)

    # LFW: grey, probe-sized copies for training and for the anonymized gallery; full-size grey photos as clear gallery
    folder = Path(tempfile.mkdtemp()) / "all"
    build_train_gallery(args.lfw, folder, set(), min_photos=2, cap=2)
    lfw_full, lfw_small = [], []
    for p in sorted(folder.iterdir()):
        pair = [cv2.imread(str(f)) for f in sorted(p.glob("*.jpg"))]
        big = [prepare(grey(im)) for im in pair]
        small = [prepare(grey(im), px) for im in pair]
        if all(big) and all(small):
            lfw_full.append(big)
            lfw_small.append(small)
    n = len(lfw_full)
    folds = np.random.default_rng(0).permutation(n) % 2
    ref_small = [prepare(grey(stills[p]), px) or prepare(grey(stills[p])) for p in people]
    print(f"{n} LFW people, {time.time() - t0:.0f}s", flush=True)

    emb, missing = {}, {}
    for r in args.recognizers:
        try:
            emb[r] = rec.load(r)
        except Exception as e:
            missing[r] = f"{type(e).__name__}: {e}"[:300]
            print("MISSING", r, missing[r], flush=True)
    assert "arcface" in emb
    clear_crops = [T._align(x[0], x[2]) for pair in zip(*lfw_full) for x in pair]
    still_crops = [T._align(grey(refs[p][0]), refs[p][2]) for p in people]
    lfw_c = {r: e(clear_crops).reshape(2, n, -1) for r, e in emb.items()}
    still_c = {r: e(still_crops) for r, e in emb.items()}

    def anon_crop(frame, box, spec):
        a = T.anonymize(frame, box, spec)
        d = T._detect(a)
        return (T._align(a, d[1]) if d is not None else T._align(a, xa.box_landmarks(box)) if args.box_align else T._crop(a, box)), d is not None and _iou(d[0], box) >= 0.5, d is None

    if args.grid:
        from eval_scaled import strength_grid
        todo = strength_grid()
    elif args.restore:
        from eval_finetuned_attacker import parse_key
        todo = [(parse_key(k), []) for k in args.restore]
        singles = Path(tempfile.mkdtemp()) / "singles"
        build_train_gallery(args.lfw, singles, {p.name for p in folder.iterdir()}, min_photos=1, cap=1)
    elif args.opacity:
        todo = [(s, []) for s in xa.opacity_grid()]
    else:
        todo = settings(args.runs, args.reid_scale) + extra_settings(args.extra, args.extra_seed,
                                                                     {s.key for s, _ in settings(args.runs, args.reid_scale)})
    res = {"method": "chokepoint", "reid_scale": args.reid_scale, "part": args.part, "parts": args.parts,
           "n_settings_total": len(todo), "n_people": len(people), "n_without_still": len(no_still), "n_probes": len(items),
           "n_tracks": int(track.max() + 1), "n_lost": lost, "n_distractors": n, "native_face_px": native_px,
           "median_face_px": px, "head": HEAD, "missing_recognizers": missing, "probe_person": who.tolist(),
           "probe_track": track.tolist(), "extra": args.extra, "extra_seed": args.extra_seed, "grid": args.grid, "box_align": args.box_align, "complete": False, "results": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mine = todo[args.part::args.parts]
    if mine and mine[0][0].method != "clear":
        mine = [(AnonSpec("clear"), [])] + mine
    for spec, searches in mine:
        if (time.time() - t0) / 60 > args.max_minutes:
            print("time limit, stopping", flush=True)
            break
        pc = [anon_crop(x, b, spec) for x, b in items]
        fallback = float(np.mean([v[2] for v in pc]))
        pc = [v[:2] for v in pc]
        lc = [anon_crop(x[0], x[1], spec)[0] for pair in zip(*lfw_small) for x in pair]
        sc = [anon_crop(x[0], x[1], spec)[0] for x in ref_small]
        r = {"spec": asdict(spec), "key": spec.key, "utility": float(np.mean([f for _, f in pc])), "fallback": fallback, "det": pack([f for _, f in pc]),
             "searches": searches, "recognizers": {}}
        for name, e in emb.items():
            r["recognizers"][name] = score(e([c for c, _ in pc]), who, track, still_c[name], e(sc), lfw_c[name],
                                           e(lc).reshape(2, n, -1), folds)
        if args.restore and spec.method != "clear":
            import eval_restorer as er
            P = []
            for f in sorted(singles.glob("*/*.jpg")):
                full = grey(cv2.imread(str(f)))
                d = T._detect(full)
                v = d and er.pair(T, full, px / d[0][2], spec, _iou, on_box=args.box_align)
                if v:
                    P.append(v[:2])
            net, info = er.train(np.stack([p[0] for p in P]), np.stack([p[1] for p in P]), log=lambda s: print(s, flush=True),
                                 budget=args.max_minutes * 60 - (time.time() - t0))
            e, R = emb["arcface"], lambda crops: er.restore(net, crops)
            r["restored"] = score(e(R([c for c, _ in pc])), who, track, still_c["arcface"], e(R(sc)), lfw_c["arcface"],
                                  e(R(lc)).reshape(2, n, -1), folds)
            r["restorer_train"] = {**info, "n_photos": len(P)}
            print("restored", {u: {a: round(x["acc"], 3) for a, x in w.items()} for u, w in r["restored"].items()}, flush=True)
        res["results"].append(r)
        res["complete"] = len(res["results"]) == len(mine)
        args.out.write_text(json.dumps(res, default=str))
        print(f"{spec.key}: utility {r['utility']:.3f} " + " | ".join(
            f"{k} " + " ".join(f"{u}:{a}={x['acc']:.3f}" for u, w in v.items() for a, x in w.items() if a in ("raw_clear", "trained"))
            for k, v in r["recognizers"].items()) + f" [{time.time() - t0:.0f}s]", flush=True)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
