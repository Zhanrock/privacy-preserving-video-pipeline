"""
eval_person_reid.py -- a published person re-identification network on what an anonymizer leaves (mock review 2026-12-30h, M1)
==============================================================================================================================
Called by experiments/run_one.sh (method "r31a"). No LLM calls.

The wide-view attackers of eval_context.py were a face recognizer and an ImageNet network. OSNet (Zhou et al.) is trained to tell people apart by
body and clothes. It gets a crop of head and body (extra_anonymizers.person_view).
  --data  ChokePoint, full 800 x 600 frames, the probes of eval_fullframe.py (three frames per track). The adversary holds other footage of the
          same people from the same day: probe = one track, gallery = the CLEAR tracks of all people in the other sequences (S1 ... S4), or the
          same tracks anonymized ("matched"). Score of a person = the best of that person's gallery tracks. "far" also demands another camera.
  --lfw   the photos and galleries of eval_context.py, OSNet on the person view and on the whole photo.
Hits only are stored.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def rank1(probe, gallery, person, session, camera, far=False):
    """probe, gallery: (tracks, dims) unit rows of the same tracks. Returns (hits, usable): usable probes have their person in the gallery."""
    S = probe @ gallery.T
    hit, ok = np.zeros(len(probe), bool), np.zeros(len(probe), bool)
    for i in range(len(probe)):
        allowed = session != session[i]
        if far:
            allowed &= camera != camera[i]
        if not (allowed & (person == person[i])).any():
            continue
        ok[i] = True
        j = np.flatnonzero(allowed)[S[i, allowed].argmax()]
        hit[i] = person[j] == person[i]
    return hit, ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path)
    ap.add_argument("--lfw", type=Path)
    ap.add_argument("--reid-scale", type=float, default=1.0)
    ap.add_argument("--keys", nargs="+", required=True)
    ap.add_argument("--portal", default="P1E")
    ap.add_argument("--train", type=int, default=0, help="also attackers that learn from covered crops of other people; epochs of fine-tuning (run 2027-01-01-c)")
    ap.add_argument("--found", action="store_true", help="also whether YuNet finds a face and YOLOX a person there (run 2027-01-01-b)")
    ap.add_argument("--gallery-portal", help="also name the tracks from the clear tracks of this portal")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    import extra_anonymizers as xa
    import recognizers as rec
    import third_party as tp
    from eval_context import half, load_resnet
    from eval_finetuned_attacker import parse_key
    from eval_scaled import pack
    from eval_trained_attacker import build_train_gallery
    from privacy_pipeline.attacks.reid_eval import ReIDEvaluator

    class Tools(ReIDEvaluator):
        def __init__(self):
            self._det = cv2.FaceDetectorYN.create(str(REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "", (320, 320),
                                                  score_threshold=0.45, nms_threshold=0.3)

        def anonymize(self, frame, box, spec):
            return xa.anonymize(frame, box, spec) if isinstance(spec, xa.ExtraSpec) else super().anonymize(frame, box, spec)

    T = Tools()
    res50 = load_resnet()
    sq = lambda ims: [cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA if c.shape[0] > 224 else cv2.INTER_LINEAR) for c in ims]   # noqa: E731
    nets = {"osnet_ain": tp.person("osnet_ain"), "osnet": tp.person("osnet"), "resnet50": lambda ims: res50(sq(ims))}
    res = {"method": "person_reid", "reid_scale": args.reid_scale, "weights": {n: tp.sha(n + ".pth") for n in ("osnet_ain", "osnet")}, "commits": tp.COMMITS,
           "complete": False, "video": [], "photos": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.data:
        import eval_fullframe as ff
        from eval_chokepoint import TARGET_SMALL

        def load(portal):
            """Probes of one portal: items (frame, box), the track of each, and per track person, session, camera."""
            want = ff.wanted(args.data / f"{portal}.tar.xz")
            E = ff.eyes(args.data / "groundtruth.tar.xz", {s for s, _ in want})
            F = ff.frames(sorted(args.data.glob(f"{portal}_S*.tar.xz")), want)
            n_want, rows, lost, missing = sum(map(len, want.values())), [], 0, 0
            for (s, f), ps in sorted(want.items()):
                for p in ps:
                    if (s, f) not in F or (s, f, p) not in E:
                        missing += 1
                        continue
                    w, c = ff.window(F[s, f], E[s, f, p])
                    d = T._detect(w)
                    if d is None or not (d[0][0] <= c[0] <= d[0][0] + d[0][2] and d[0][1] <= c[1] <= d[0][1] + d[0][3]):
                        lost += 1
                        continue
                    dx, dy = E[s, f, p][0] - c[0], E[s, f, p][1] - c[1]
                    rows.append((s, f, p, (int(round(d[0][0] + dx)), int(round(d[0][1] + dy)), d[0][2], d[0][3])))
            assert rows and missing <= 0.1 * n_want, f"{missing} of {n_want} probes not found"
            factor = 1.0 if args.reid_scale == 1.0 else TARGET_SMALL / float(np.median([r[3][2] for r in rows]))
            items = []
            for s, f, p, b in rows:
                im = F[s, f] if factor == 1.0 else cv2.resize(F[s, f], None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
                items.append((im, tuple(int(round(v * factor)) for v in b)))
            ids = {}
            track = np.array([ids.setdefault((s, p), len(ids)) for s, _, p, _ in rows])
            person = np.array([p for _, p in ids])
            session, camera = (np.array([s.split("_")[k] for s, _ in ids]) for k in (1, 2))
            info = {"portal": portal, "wanted": n_want, "missing": missing, "probes": len(rows), "lost": lost, "tracks": len(ids), "people": len(set(person)), "person": [str(p) for p in person],
                    "session": session.tolist(), "camera": camera.tolist(), "median_face_px": float(np.median([b[2] for _, b in items]))}
            print({k: v for k, v in info.items() if not isinstance(v, list)}, f"[{time.time() - t0:.0f}s]", flush=True)
            return items, track, person, session, camera, info

        items, track, person, session, camera, res["video_info"] = load(args.portal)

        def tracks(e, ims, track=track):
            z = e(ims)
            M = np.zeros((track.max() + 1, z.shape[1]))
            np.add.at(M, track, z)
            return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-10)

        clear = {m: tracks(e, [xa.person_view(im, b) for im, b in items]) for m, e in nets.items()}
        if args.found:
            from eval_person_utility import YOLOX_PATH, Yolox

            yolox, yn = Yolox(YOLOX_PATH), cv2.FaceDetectorYN.create(str(REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "", (320, 320), score_threshold=0.45, nms_threshold=0.3)

            def faces_in(im):
                yn.setInputSize(im.shape[1::-1])
                f = yn.detect(im)[1]
                return [] if f is None else [(q[0], q[1], q[0] + q[2], q[1] + q[3]) for q in f]
        other = None
        if args.gallery_portal:                     # the same people at the other portal, recorded a month apart (run 2027-01-01-a)
            o_items, o_track, o_person, *_, res["gallery_info"] = load(args.gallery_portal)
            other = {m: tracks(e, [xa.person_view(im, b) for im, b in o_items], o_track) for m, e in nets.items()}
        for key in args.keys:
            spec = parse_key(key)
            A = [T.anonymize(im, b, spec) for im, b in items]
            crops = [xa.person_view(a, b) for a, (_, b) in zip(A, items)]
            r = {"key": key, "attack": {}}
            if args.found:                                 # what software still finds: the middle of the clear face lies in a box
                mid = [(b[0] + b[2] / 2, b[1] + b[3] / 2) for _, b in items]
                inside = lambda bs, c: any(x0 <= c[0] <= x1 and y0 <= c[1] <= y1 for x0, y0, x1, y1 in bs)      # noqa: E731
                r["found"] = {"face": pack([inside(faces_in(a), c) for a, c in zip(A, mid)]), "person": pack([inside([q[:4] for q in yolox(a)], c) for a, c in zip(A, mid)]),
                              "middle_changed": pack([bool((a[int(c[1]), int(c[0])] != im[int(c[1]), int(c[0])]).any()) for a, c, (im, _) in zip(A, mid, items)])}
                print(key, {k: round(float(np.unpackbits(np.frombuffer(bytes.fromhex(v), np.uint8))[:len(A)].mean()), 3) for k, v in r["found"].items()}, flush=True)
            for m, e in nets.items():
                z = tracks(e, crops)
                r["attack"][m] = {}
                for g, G in (("clear", clear[m]), ("matched", z)):
                    for far in (False, True):
                        h, ok = rank1(z, G, person, session, camera, far)
                        r["attack"][m][g + ("_far" if far else "")] = {"acc": float(h[ok].mean()), "n": int(ok.sum()), "hits": pack(h), "usable": pack(ok)}
                if other:
                    G = {"other_clear": other[m]}
                    if key != "clear":
                        G["other_matched"] = tracks(e, [xa.person_view(T.anonymize(im, b, spec), b) for im, b in o_items], o_track)
                    shared = np.isin(o_person, person)            # gallery: the people seen at both portals
                    use = np.isin(person, o_person)
                    for g, M in G.items():
                        h = o_person[shared][(z @ M[shared].T).argmax(1)] == person
                        r["attack"][m][g] = {"acc": float(h[use].mean()), "n": int(use.sum()), "people": len(set(person[use])), "hits": pack(h), "usable": pack(use)}
            if args.train and key != "clear":               # attackers that learn from covered crops of other people (run 2027-01-01-c)
                import person_trained as pt

                o_crops = [xa.person_view(T.anonymize(im, b, spec), b) for im, b in o_items]
                fp, fo = person[track], o_person[o_track]      # the person in each crop
                Z = {m: (e(crops), e(o_crops)) for m, e in nets.items()}
                C = {m: e([xa.person_view(im, b) for im, b in items]) for m, e in nets.items()}
                H = {}
                for half, test in enumerate(pt.halves(list(person) + list(o_person))):
                    a, b2 = ~np.isin(fp, list(test)), ~np.isin(fo, list(test))
                    y = np.concatenate([fp[a], fo[b2]])
                    assert not set(y) & test
                    tuned = pt.tune(tp.network("osnet_ain"), [c for c, q in zip(crops, a) if q] + [c for c, q in zip(o_crops, b2) if q], y, epochs=args.train, log=lambda s: print(s, flush=True))
                    sets = {**{"linear_" + m: (Z[m][0], Z[m][1], C[m]) for m in nets}, "tuned_osnet_ain": (tuned(crops), tuned(o_crops), tuned([xa.person_view(im, b) for im, b in items]))}
                    for m, (z0, z1, c0) in sets.items():
                        w = pt.whitener(np.concatenate([z0[a], z1[b2]]), y)
                        probe = pt.track_means(w(z0), track)
                        mine = np.isin(person, list(test))
                        for g, G in (("matched", probe), ("clear", pt.track_means(w(c0), track))):
                            for far in (False, True):
                                h, ok = rank1(probe, G, person, session, camera, far)
                                S = H.setdefault((m, g + ("_far" if far else "")), [np.zeros(len(person), bool), np.zeros(len(person), bool)])
                                S[0][mine], S[1][mine] = h[mine], ok[mine]
                for (m, g), (h, ok) in H.items():
                    r["attack"].setdefault(m, {})[g] = {"acc": float(h[ok].mean()), "n": int(ok.sum()), "hits": pack(h), "usable": pack(ok)}
            res["video"].append(r)
            args.out.write_text(json.dumps(res))
            print("video", key, {m: {g: round(x["acc"], 3) for g, x in v.items()} for m, v in r["attack"].items()}, f"[{time.time() - t0:.0f}s]", flush=True)

    if args.lfw:
        root, names, items = Path(tempfile.mkdtemp()) / "all", [], []
        build_train_gallery(args.lfw, root, set(), min_photos=2, cap=2)
        for p in sorted(root.iterdir()):
            v = []
            for f in sorted(p.glob("*.jpg")):
                full = cv2.imread(str(f))
                small = full if args.reid_scale == 1.0 else cv2.resize(full, None, fx=args.reid_scale, fy=args.reid_scale, interpolation=cv2.INTER_AREA)
                a, b = T._detect(full), T._detect(small)
                if a and b:
                    v.append((full, a[0], small, b[0]))
            if len(v) == 2:
                names.append(p.name)
                items.append(v)
        n, people = len(names), np.array(names)
        folds = np.random.default_rng(0).permutation(n) % 2
        flat = [v[g] for g in (0, 1) for v in items]
        views = {"person": xa.person_view, "photo": lambda im, b: im}
        use = {m: nets[m] for m in ("osnet_ain", "osnet")}
        clear = {(m, k): e([f(im, b) for im, b, _, _ in flat]).reshape(2, n, -1) for m, e in use.items() for k, f in views.items()}
        res["n_people"], res["folds"] = n, folds.tolist()
        for key in args.keys:
            spec = parse_key(key)
            anon = [T.anonymize(s, b, spec) for _, _, s, b in flat]
            r = {"key": key, "attack": {f"{m}_{k}": half(e([f(a, x[3]) for a, x in zip(anon, flat)]).reshape(2, n, -1), clear[m, k], people, folds)
                                        for m, e in use.items() for k, f in views.items()}}
            res["photos"].append(r)
            args.out.write_text(json.dumps(res))
            print("photos", key, {m: {a: round(x["acc"], 3) for a, x in v.items()} for m, v in r["attack"].items()}, f"[{time.time() - t0:.0f}s]", flush=True)
    res["complete"], res["minutes"] = True, (time.time() - t0) / 60
    args.out.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
