"""Scaled evaluation and trained-attacker objective, on synthetic embeddings (no models, no data)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT / "scripts"), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

pytest.importorskip("scipy")


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def make(n=200, d=300, noise=0.3, distort=None, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, d))
    clear = unit(base[None] + noise * rng.normal(size=(2, n, d)))
    anon = base[None] + noise * rng.normal(size=(2, n, d))
    if distort is not None:
        anon = anon @ distort
    return unit(anon), clear, np.array([f"p{i:04d}" for i in range(n)]), rng.permutation(n) % 2


def test_pack_round_trip():
    import eval_scaled as es
    h = np.random.default_rng(1).random(1683) < 0.2
    assert (es.unpack(es.pack(h), len(h)) == h).all()


def test_clear_signal_is_found_and_noise_is_chance():
    import eval_scaled as es
    r = es.score(*make())
    assert r["raw_clear"]["acc"] > 0.95 and r["raw_matched"]["acc"] > 0.95
    anon, clear, people, folds = make()
    rng = np.random.default_rng(5)
    r = es.score(unit(rng.normal(size=anon.shape)), clear, people, folds)
    for k, v in r.items():
        assert v["acc"] < 0.05, (k, v["acc"])       # no attacker may invent signal


def test_trained_head_undoes_a_distortion_the_clear_gallery_cannot():
    import eval_scaled as es
    q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(300, 300)))
    r = es.score(*make(n=600, distort=q))
    assert r["raw_clear"]["acc"] < 0.05
    assert r["trained"]["acc"] > r["raw_clear_half"]["acc"] + 0.3


def test_hits_are_per_person_and_average_to_accuracy():
    import eval_scaled as es
    anon, clear, people, folds = make(noise=1.5)
    r = es.score(anon, clear, people, folds)
    for v in r.values():
        h = np.array([es.unpack(s, len(people)) for s in v["hits"]])
        assert h.mean() == pytest.approx(v["acc"])


def test_replay_threshold_drops_only_low_confidence():
    import eval_recall_full as er
    from privacy_pipeline.anonymizer.detectors import DetectedRegion
    regions = [[DetectedRegion(0, 0, 9, 9, "face", confidence=c) for c in (0.35, 0.6, 0.9)], []]
    rp = er.Replay(regions, 0.6)
    assert [len(rp.detect(None)), len(rp.detect(None))] == [2, 0]


def test_trained_objective_charges_the_better_attacker(monkeypatch):
    import trained_objective as to
    from privacy_pipeline.attacks.reid_eval import AnonSpec, ReIDEvaluator
    anon, clear, people, _ = make(n=400, distort=np.linalg.qr(np.random.default_rng(3).normal(size=(300, 300)))[0])

    def side(idx, splits=False):
        o = to.TrainedReID.__new__(to.TrainedReID)
        o.ids = np.repeat(people[idx], 2)
        o._gallery_emb = clear[:, idx].transpose(1, 0, 2).reshape(-1, 300)
        o.emb = anon[:, idx].transpose(1, 0, 2).reshape(-1, 300)
        return o
    t, e = side(np.arange(100, 400)), side(np.arange(100))
    e._train, e._keep, e._cache = t, np.ones(600, bool), {}
    e._splits = [(np.arange(0, 200, 2), np.arange(1, 200, 2))]
    e.chance, e.upper_bound = 0.01, 1.0
    monkeypatch.setattr(to, "embed_anon", lambda o, s: (o.emb, 1.0))
    for plain in (0.0, 1.0):
        e._cache.clear()
        monkeypatch.setattr(ReIDEvaluator, "evaluate", lambda self, s, p=plain: {"attack_acc": p, "privacy": 1 - p})
        r = e.evaluate(AnonSpec("gaussian", 45))
        assert r["attack_acc_trained"] > 0.3
        assert r["attack_acc"] == max(plain, r["attack_acc_trained"])
    assert json.dumps(r)


def test_best_of_first_evaluations_differs_from_whole_search():
    """settings_at must cut the search before picking, on the committed runs."""
    import eval_scaled as es
    runs = [ROOT / "results" / r for r in ("2026-12-14-a", "2026-12-14-b", "2026-12-15-a")]
    if not runs[0].exists():
        pytest.skip("results not in this checkout")
    for scale in (1.0, 0.3):
        todo = es.settings_at(runs, scale, [10, 20], ["opro_dedup", "tpe", "random_matched"])
        s = [x for _, v in todo for x in v]
        for m in ("opro_dedup", "tpe", "random_matched"):
            assert sum(x["method"] == m and x["evals"] == 10 for x in s) == 25
            assert sum(x["method"] == m and x["evals"] == 20 for x in s) == 10
        assert all(x["best_iteration"] <= x["evals"] for x in s)
        assert todo[0][0].method == "clear" and not todo[0][1]


def test_chokepoint_frames_and_scores():
    import eval_chokepoint as ec
    assert ec.pick([f"{i:03d}" for i in range(40)]) == ["010", "020", "030"]
    rng = np.random.default_rng(0)
    lfw = rng.normal(size=(300, 300))
    port = rng.normal(size=(20, 300))
    noisy = lambda b, s: unit(b + s * rng.normal(size=b.shape))          # noqa: E731
    person = np.repeat(np.arange(20), 6)
    track = np.repeat(np.arange(40), 3)
    lc, la = np.stack([noisy(lfw, .3)] * 2), np.stack([noisy(lfw, .3), noisy(lfw, .3)])
    args = (person, track, noisy(port, .3), noisy(port, .3), lc, la, rng.permutation(300) % 2)
    good = ec.score(noisy(port[person], 4.5), *args)
    assert good["track"]["raw_clear"]["acc"] > good["frame"]["raw_clear"]["acc"] > 0.5     # linking frames helps
    null = ec.score(unit(rng.normal(size=(120, 300))), *args)
    assert all(v["acc"] < 0.08 for u in null.values() for v in u.values())


def test_chokepoint_reads_tracks_and_stills(tmp_path):
    import io
    import tarfile

    import cv2
    import eval_chokepoint as ec
    faces, stills = tmp_path / "P1E.tar.xz", tmp_path / "Still.tar.xz"

    def add(t, name, im):
        b = cv2.imencode(Path(name).suffix.lower(), im)[1].tobytes()
        i = tarfile.TarInfo(name)
        i.size = len(b)
        t.addfile(i, io.BytesIO(b))
    with tarfile.open(faces, "w:xz") as t:
        for p in ("0003", "0001"):
            for k in (5, 1, 2, 8, 4, 6, 7, 3):
                add(t, f"P1E_S1_C1/{p}/{k:08d}.pgm", np.full((96, 96), 10 * k, np.uint8))
        add(t, "P1E_S1_C1/all.pgm", np.zeros((96, 96), np.uint8))          # the folder also holds one stray file
    with tarfile.open(stills, "w:xz") as t:
        add(t, "Neutral/ID0001.JPG", np.zeros((2672, 4000, 3), np.uint8))
        add(t, "Smile/ID0003.JPG", np.zeros((2672, 4000, 3), np.uint8))
    tr = ec.read_tracks(faces)
    assert sorted(tr) == [("P1E_S1_C1", "0001"), ("P1E_S1_C1", "0003")]
    assert [int(x[0, 0, 0]) for x in tr["P1E_S1_C1", "0001"]] == [30, 50, 70]
    st = ec.read_stills(stills)
    assert list(st) == ["0001"] and st["0001"].shape[1] == 1000
