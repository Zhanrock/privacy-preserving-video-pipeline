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
