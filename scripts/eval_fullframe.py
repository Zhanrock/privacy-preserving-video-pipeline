"""
eval_fullframe.py -- the video test on ChokePoint's full 800 x 600 frames (mock review 2026-12-30c, M2)
=======================================================================================================
Called by experiments/run_one.sh (method "r30c"). No LLM calls.

eval_chokepoint.py uses the data set's 96 x 96 grey face crops. A mask with a margin covers such a crop completely, and a detector sees no
surroundings. Here the SAME frames of the same tracks are cut from the full colour frames (P1E_S1 ... S4): a square window of WINDOW px
centred between the annotated eyes, which holds head, shoulders and background.
  gallery    the neutral still of every person, plus LFW people as distractors (as eval_chokepoint.py), here in colour
  attackers  plain and linear head with ArcFace on the aligned crop (aligned on the box where no face is found); the same after restoration by
             the U-Net of eval_restorer.py; plain and head with ArcFace and ResNet-50 on a view of 3 face widths (eval_context.py)
Only hits by person index are stored.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_chokepoint import TARGET_SMALL, pick, read_stills, score  # noqa: E402
from eval_scaled import pack  # noqa: E402

WINDOW = 400


def wanted(crops: Path):
    """{(sequence, frame number): [(person)]} for the frames eval_chokepoint.py uses."""
    tracks = defaultdict(list)
    with tarfile.open(crops) as t:
        for m in t:
            p = PurePosixPath(m.name)
            if m.isfile() and p.suffix == ".pgm" and len(p.parts) >= 3:
                tracks[p.parts[-3], p.parts[-2]].append(p.name)
    out = defaultdict(list)
    for (seq, person), names in tracks.items():
        for n in pick(names):
            out[seq, int(PurePosixPath(n).stem)].append(person)
    return out


def eyes(groundtruth: Path, sequences):
    """{(sequence, frame, person): (x, y) between the eyes}."""
    out = {}
    with tarfile.open(groundtruth) as t:
        for m in t:
            s = PurePosixPath(m.name).stem
            if m.isfile() and s in sequences:
                for fr in ET.fromstring(t.extractfile(m).read()).iter("frame"):
                    for p in fr.iter("person"):
                        e = [p.find("leftEye"), p.find("rightEye")]
                        if None not in e:
                            out[s, int(fr.get("number")), p.get("id")] = tuple(np.mean([float(q.get(a)) for q in e]) for a in "xy")
    return out


def frames(archives, want):
    """{(sequence, frame): image} from nested archives <session>.tar.xz / <sequence>.tar.xz / .../<frame>.jpg."""
    out = {}
    for a in archives:
        with tarfile.open(a) as t:
            for m in t:
                if not m.isfile() or ".tar" not in m.name:
                    continue
                seq = PurePosixPath(m.name).name.split(".tar")[0]
                with tarfile.open(fileobj=io.BytesIO(t.extractfile(m).read())) as u:
                    for q in u:
                        p = PurePosixPath(q.name)
                        if q.isfile() and p.suffix.lower() in (".jpg", ".png", ".pgm") and p.stem.isdigit() and (seq, int(p.stem)) in want:
                            out[seq, int(p.stem)] = cv2.imdecode(np.frombuffer(u.extractfile(q).read(), np.uint8), cv2.IMREAD_COLOR)
    return out


def window(im, c, size=WINDOW):
    H, W = im.shape[:2]
    x, y = (int(np.clip(round(v) - size // 2, 0, max(n - size, 0))) for v, n in zip(c, (W, H)))
    return im[y:y + size, x:x + size], (c[0] - x, c[1] - y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="folder with P1E, Still, groundtruth and P1E_S*.tar.xz")
    ap.add_argument("--lfw", type=Path, required=True)
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--keys", nargs="+", default=[])
    ap.add_argument("--grid", action="store_true", help="the strength grid of 24-a, aligned ArcFace only (2026-12-30-d)")
    ap.add_argument("--runs", type=Path, nargs="+", default=[], help="the candidates of 20-b, aligned ArcFace only (2026-12-30-d)")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--restore", nargs="*", default=[])
    ap.add_argument("--max-minutes", type=float, default=150)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    if bool(args.keys) + args.grid + bool(args.runs) != 1:
        ap.error("give exactly one of --keys, --grid, --runs")
    import eval_restorer as er
    import extra_anonymizers as xa
    import recognizers as rec
    from eval_context import load_resnet
    from eval_finetuned_attacker import parse_key
    from eval_trained_attacker import build_train_gallery
    from privacy_pipeline.attacks.reid_eval import ReIDEvaluator, _iou

    class Tools(ReIDEvaluator):
        def __init__(self):
            self._det = cv2.FaceDetectorYN.create(str(REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "", (320, 320),
                                                  score_threshold=0.45, nms_threshold=0.3)

        def anonymize(self, frame, box, spec):
            return xa.anonymize(frame, box, spec) if isinstance(spec, xa.ExtraSpec) else super().anonymize(frame, box, spec)

    T = Tools()
    want = wanted(args.data / "P1E.tar.xz")
    E = eyes(args.data / "groundtruth.tar.xz", {s for s, _ in want})
    F = frames(sorted(args.data.glob("P1E_S*.tar.xz")), want)
    n_want = sum(map(len, want.values()))
    print(f"{n_want} probes wanted, {len(F)} of {len(want)} frames read, {len(E)} annotated eyes [{time.time() - t0:.0f}s]", flush=True)
    got = [(s, f, p, *window(F[s, f], E[s, f, p])) for (s, f), ps in sorted(want.items()) for p in ps if (s, f) in F and (s, f, p) in E]
    assert got, "no probe found"
    widths = [d[0][2] for *_, w, _ in got for d in [T._detect(w)] if d]
    native = float(np.median(widths))
    factor = 1.0 if args.reid_scale == 1.0 else TARGET_SMALL / native

    def prepare(im, width):
        d = T._detect(im)
        if d is None:
            return None
        f = width / d[0][2]
        im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
        d = T._detect(im)
        return d and (im, d[0], d[1])

    stills = {p: im for p, im in read_stills(args.data / "Still.tar.xz").items() if T._detect(im)}
    people = sorted({p for _, _, p, _, _ in got} & set(stills))
    items, who, track, ids, lost = [], [], [], {}, 0
    for s, f, p, w, c in got:
        if p not in people:
            continue
        w = w if factor == 1.0 else cv2.resize(w, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        d = T._detect(w)
        c = np.array(c) * factor
        if d is None or not (d[0][0] <= c[0] <= d[0][0] + d[0][2] and d[0][1] <= c[1] <= d[0][1] + d[0][3]):   # the annotated person, not a passer-by
            lost += 1
            continue
        items.append((w, d[0]))
        who.append(people.index(p))
        track.append(ids.setdefault((s, p), len(ids)))
    who, track = np.array(who), np.array(track)
    px = float(np.median([b[2] for _, b in items]))
    print(f"{len(items)} probes, {lost} without the person's face, {len(people)} people, {len(ids)} tracks, {native:.0f} px native, {px:.0f} px used", flush=True)

    folder, singles = Path(tempfile.mkdtemp()) / "all", Path(tempfile.mkdtemp()) / "one"
    build_train_gallery(args.lfw, folder, set(), min_photos=2, cap=2)
    build_train_gallery(args.lfw, singles, {p.name for p in folder.iterdir()}, min_photos=1, cap=1)
    full, small = [], []
    for p in sorted(folder.iterdir()):
        ims = [cv2.imread(str(f)) for f in sorted(p.glob("*.jpg"))]
        a, b = [T._detect(im) for im in ims], [prepare(im, px) for im in ims]
        if all(a) and all(b):
            full.append([(im, *d) for im, d in zip(ims, a)])
            small.append(b)
    n = len(full)
    folds = np.random.default_rng(0).permutation(n) % 2
    full, small = [v[g] for g in (0, 1) for v in full], [v[g] for g in (0, 1) for v in small]
    sf = [(stills[p], *T._detect(stills[p])) for p in people]
    ss = [prepare(stills[p], px) or prepare(stills[p], 2 * px) for p in people]
    light = not args.keys
    arc, res50 = rec.load("arcface"), None if light else load_resnet()
    V = 3
    nets = {"aligned": (arc, None), "arcface_v3": (arc, 112), "resnet50_v3": (res50, 224)}
    if light:
        nets = {"aligned": nets["aligned"]}
    cut = lambda x, s: T._align(x[0], x[2]) if s is None else xa.view(x[0], x[1], V, s)      # noqa: E731
    clear = {m: (e([cut(x, s) for x in sf]), e([cut(x, s) for x in full]).reshape(2, n, -1)) for m, (e, s) in nets.items()}
    print(f"{n} LFW people [{time.time() - t0:.0f}s]", flush=True)
    res = {"method": "fullframe", "reid_scale": args.reid_scale, "n_probes": len(items), "n_tracks": len(ids), "n_people": len(people), "n_lost": lost,
           "n_wanted": n_want, "sessions": sorted({s for s, *_ in got}), "native_face_px": native, "median_face_px": px, "n_distractors": n,
           "sweep": "grid" if args.grid else "candidates" if args.runs else "", "probe_person": who.tolist(), "probe_track": track.tolist(), "complete": False, "results": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def crop(a, box):
        d = T._detect(a)
        return (T._align(a, d[1]) if d else T._align(a, xa.box_landmarks(box))), bool(d) and _iou(d[0], box) >= 0.5, d is None

    if args.keys:
        todo = [(parse_key(k), []) for k in args.keys]
    elif args.grid:
        from eval_scaled import strength_grid
        todo = strength_grid()
    else:
        from eval_attackers import settings
        from eval_chokepoint import extra_settings
        todo = settings(args.runs, args.reid_scale)
        todo += extra_settings(60, 2020, {s.key for s, _ in todo})
    res["n_settings_total"] = len(todo)
    todo = todo[args.part::args.parts]
    if light and todo[0][0].method != "clear":
        todo = [(parse_key("clear"), [])] + todo
    for spec, searches in todo:
        key = args.keys[len(res["results"])] if args.keys else spec.key
        if (time.time() - t0) / 60 > args.max_minutes:
            print("time limit, stopping", flush=True)
            break
        A = {"p": [T.anonymize(x[0], x[1], spec) for x in items], "s": [T.anonymize(x[0], x[1], spec) for x in ss], "l": [T.anonymize(x[0], x[1], spec) for x in small]}
        box = {"p": [x[1] for x in items], "s": [x[1] for x in ss], "l": [x[1] for x in small]}
        C = {g: [crop(a, b) for a, b in zip(A[g], box[g])] for g in A}
        r = {"key": key, "utility": float(np.mean([c[1] for c in C["p"]])), "fallback": float(np.mean([c[2] for c in C["p"]])), "det": pack([c[1] for c in C["p"]]), "searches": searches, "attack": {}}
        for m, (e, s) in nets.items():
            Z = {g: [c[0] for c in C[g]] if s is None else [xa.view(a, b, V, s) for a, b in zip(A[g], box[g])] for g in A}
            r["attack"][m] = score(e(Z["p"]), who, track, clear[m][0], e(Z["s"]), clear[m][1], e(Z["l"]).reshape(2, n, -1), folds)
        if key in args.restore:
            P = []
            for f in sorted(singles.glob("*/*.jpg")):
                im = cv2.imread(str(f))
                d = T._detect(im)
                v = d and er.pair(T, im, px / d[0][2], spec, _iou, on_box=True)
                if v:
                    P.append(v[:2])
            net, info = er.train(np.stack([p[0] for p in P]), np.stack([p[1] for p in P]), log=lambda s: print(s, flush=True), budget=args.max_minutes * 60 - (time.time() - t0))
            Z = {g: er.restore(net, [c[0] for c in C[g]]) for g in C}
            r["attack"]["restored"] = score(arc(Z["p"]), who, track, clear["aligned"][0], arc(Z["s"]), clear["aligned"][1], arc(Z["l"]).reshape(2, n, -1), folds)
            r["restorer_train"] = info
        res["results"].append(r)
        r["recognizers"] = {"arcface": r["attack"]["aligned"]}
        res["complete"] = len(res["results"]) == len(todo)
        args.out.write_text(json.dumps(res))
        print(key, f"U {r['utility']:.3f}", {m: {u: {a: round(x["acc"], 3) for a, x in w.items()} for u, w in v.items()} for m, v in r["attack"].items()}, f"[{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
