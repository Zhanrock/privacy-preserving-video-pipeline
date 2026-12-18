"""Config text written by the random-search baseline must parse back to the
spec it was built from, or the baseline searches a different space than it
reports. Also pins the 2026-12-12 detector-parsing fix."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import random_search_baseline as rsb  # noqa: E402
import textgrad_pipeline_v2 as tgp  # noqa: E402


def test_initial_config_is_haar():
    # RetinaFace is only named as a planned upgrade in the initial config.
    assert tgp.parse_config_to_detector_spec(tgp.INITIAL_PIPELINE_CONFIG)["detector_type"] == "haar_cascade"


def test_every_baseline_config_round_trips():
    for det in rsb.DETECTORS:
        for conf in rsb.CONF:
            for pad in rsb.PADDING:
                for method, mode, strength in rsb.STRENGTHS:
                    s = tgp.parse_config_to_detector_spec(rsb.config_text(det, conf, pad, method, mode, strength))
                    assert s["detector_type"] == det
                    assert s["conf_threshold"] == conf
                    assert s["padding"] == pad
                    assert s["blur_method"] == method
                    if method != "solid":
                        assert s["blur_mode"] == mode
                        assert s["blur_strength"] == float(strength)


# --- 2026-12-13: baselines over the LLM loops' own (continuous) space -------

import random  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402

import search_space as sp  # noqa: E402


def _check_round_trip(p):
    s = tgp.parse_config_to_detector_spec(sp.text(p))
    m, mode = sp.form_of(p["form"])
    assert s["detector_type"] == p["det"]
    assert s["conf_threshold"] == p["conf"]
    assert s["padding"] == p["pad"]
    assert s["blur_method"] == m
    if m != "solid":
        assert s["blur_mode"] == mode
        assert s["blur_strength"] == float(p["strength"])
        lo, hi = sp.FORMS[(m, mode)]
        assert lo <= p["strength"] <= hi
        if p["form"] == "gaussian_absolute":
            assert p["strength"] % 2 == 1


def test_matched_space_samples_round_trip():
    rng = random.Random(0)
    for _ in range(2000):
        _check_round_trip(sp.sample(rng))
    _check_round_trip(sp.INITIAL)


def test_tpe_proposes_valid_points(monkeypatch):
    pytest.importorskip("optuna")
    import search_baselines as sb

    def fake_score(p):
        _check_round_trip(p)
        return {"privacy_score": 0.5, "utility_score": p["pad"] / 30, "spec": {}, "reid": None}

    res = {"iterations": []}
    monkeypatch.setattr(sb, "record", lambda results, i, p, m, t0: results["iterations"].append(p))
    sb.run_tpe(types.SimpleNamespace(seed=0, evals=12), fake_score, res,
               {"privacy_score": 0.1, "utility_score": 0.9})
    assert len(res["iterations"]) == 12


def test_opro_reply_parsing():
    import opro_search as op
    import textgrad_compact as tgc

    reply = "Here you go:\n```\n" + tgc.INITIAL + "```\nThis should help."
    block = op.extract_block(reply)
    assert block == tgc.INITIAL
    assert tgp.parse_config_to_detector_spec(block)["detector_type"] == "haar_cascade"


# --- 2026-12-13: strength lines the LLM writes as "template = value" --------

def _llm_block(strength_line, method):
    return ("Privacy-Preserving Video Analytics Pipeline Configuration\n"
            "Detection Model: YuNet\nDetection confidence threshold: 0.5\n"
            f"Padding around detected face: 15px\nBlur method: {method}\n{strength_line}\n")


def test_template_equals_value_forms_parse():
    s = tgp.parse_config_to_detector_spec(_llm_block("Blur strength: N blocks across the face = 8", "pixelate"))
    assert (s["blur_method"], s["blur_mode"], s["blur_strength"]) == ("pixelate", "relative", 8.0)
    s = tgp.parse_config_to_detector_spec(_llm_block("Blur strength: kernel P% of face width = 70", "gaussian"))
    assert (s["blur_method"], s["blur_mode"], s["blur_strength"]) == ("gaussian", "relative", 70.0)
    s = tgp.parse_config_to_detector_spec(_llm_block("Block size: B px = 6", "pixelate"))
    assert (s["blur_method"], s["blur_mode"], s["blur_strength"]) == ("pixelate", "absolute", 6.0)
    s = tgp.parse_config_to_detector_spec(_llm_block("Blur strength: Gaussian kernel size = 71", "gaussian"))
    assert (s["blur_method"], s["blur_mode"], s["blur_strength"]) == ("gaussian", "absolute", 71.0)


def test_dedup_detects_exact_repeats_only():
    import textgrad_compact as tgc
    a = tgp.parse_config_to_detector_spec(_llm_block("Blur strength: Gaussian kernel size = 71", "gaussian"))
    b = tgp.parse_config_to_detector_spec(_llm_block("Blur strength: Gaussian kernel size = 73", "gaussian"))
    hist = [{"spec": b}, {"spec": a}]
    assert tgc.repeat_of(dict(a), hist) == 1
    assert tgc.repeat_of(dict(a), hist[:1]) is None


# --- 2026-12-14: bare "template value" form; seeded random starts ------------

def test_template_bare_value_forms_parse():
    # run 2026-12-13-b, textgrad_compact x1 r0 step 3 was scored as pixelate 25 px
    s = tgp.parse_config_to_detector_spec(_llm_block("Blur strength: N blocks across the face 6", "pixelate"))
    assert (s["blur_method"], s["blur_mode"], s["blur_strength"]) == ("pixelate", "relative", 6.0)
    s = tgp.parse_config_to_detector_spec(_llm_block("Blur strength: kernel P% of face width 70", "gaussian"))
    assert (s["blur_method"], s["blur_mode"], s["blur_strength"]) == ("gaussian", "relative", 70.0)


def test_start_point_is_seeded_shared_and_parses():
    import search_space as sp
    assert sp.start_point(None) == sp.INITIAL
    for seed in range(2000, 2020):
        p = sp.start_point(seed)
        assert p == sp.start_point(seed)          # same start for every method of a repeat
        assert p["form"] != "solid_absolute"
        s = tgp.parse_config_to_detector_spec(sp.text(p))
        assert s["blur_method"] == sp.form_of(p["form"])[0]
        assert s["blur_mode"] == sp.form_of(p["form"])[1]
        assert s["blur_strength"] == float(p["strength"])
        assert s["padding"] == p["pad"] and s["conf_threshold"] == p["conf"]


def test_baseline_configs_unchanged_by_parser_fix():
    # every config text the free baselines can write parses as before (no "N" after "across the face")
    import random
    import search_space as sp
    rng = random.Random(0)
    for _ in range(500):
        p = sp.sample(rng)
        s = tgp.parse_config_to_detector_spec(sp.text(p))
        assert s["blur_method"] == sp.form_of(p["form"])[0]
        if p["form"] != "solid_absolute":
            assert s["blur_strength"] == float(p["strength"])


def test_lhs_points_valid_stratified_and_seeded():
    import search_baselines as sb
    for seed in range(20):
        pts = sb.lhs_points(10, seed)
        assert len(pts) == 10
        for p in pts:
            _check_round_trip(p)
        assert len({p["form"] for p in pts}) == len(sp.FORM_NAMES)   # 10 strata over 5 forms: each twice
        assert len({p["det"] for p in pts}) == len(sp.DETECTORS)
        assert len({int((p["conf"] - 0.3) / 0.06 - 1e-9) for p in pts}) >= 9  # one conf per stratum (rounding)
    assert sb.lhs_points(10, 3) == sb.lhs_points(10, 3)
    assert sb.lhs_points(10, 3) != sb.lhs_points(10, 4)


# --- 2026-12-15: stall rule, TPE hand-over, Haar-free TPE, held-out check ----

def _h(method, mode, strength, value):
    return {"spec": {"detector_type": "yunet", "conf_threshold": 0.5, "padding": 5, "blur_method": method,
                     "blur_mode": mode, "blur_strength": strength},
            "privacy_score": value, "utility_score": 1.0, "recall": 0.9, "reid": None}


def test_stall_rule_fires_only_when_stalled():
    import opro_search as op
    rel = [_h("pixelate", "relative", n, v) for n, v in ((8, .04), (12, .21), (10, .26), (9, .15), (11, .262), (13, .1))]
    assert op.stalled_forms(rel, 0, 0) is None                        # rule off
    assert op.stalled_forms(rel[:3], 3, 0) is None                    # too early
    assert op.stalled_forms(rel[:4], 3, 0) is None                    # still improving on the start
    assert op.stalled_forms(rel, 3, 0) == {("pixelate", "relative")}  # +0.002 is not progress
    assert op.stalled_forms(rel, 3, 4) is None                        # explored recently: let it follow up
    note = op.explore_note(rel, {("pixelate", "relative")}, 3)
    assert "never tried" in note and "instead: gaussian, kernel in px" in note


def test_llm_specs_map_to_valid_tpe_points():
    import search_baselines as sb
    for m, mode, s in (("pixelate", "relative", 10.4), ("pixelate", "relative", 60), ("gaussian", "absolute", 70),
                       ("gaussian", "relative", 73.5), ("solid", "absolute", 31)):
        _check_round_trip(sb.point_of_spec(_h(m, mode, s, 0)["spec"]))


def _run_tpe(monkeypatch, **kw):
    import search_baselines as sb
    got = []
    monkeypatch.setattr(sb, "record", lambda results, i, p, m, t0: got.append((i, p)))
    sb.run_tpe(types.SimpleNamespace(seed=1, evals=8, start_seed=kw.pop("start_seed", 2001)),
               lambda p: {"privacy_score": 0.5, "utility_score": p["pad"] / 30}, {"iterations": kw.pop("its", [])},
               {"privacy_score": 0.1, "utility_score": 0.9}, **kw)
    return got


def test_tpe_hand_over_and_no_haar(monkeypatch):
    pytest.importorskip("optuna")
    import search_baselines as sb
    prior = [(sb.point_of_spec(_h("pixelate", "relative", n, 0)["spec"]), n / 20) for n in range(4, 10)]
    got = _run_tpe(monkeypatch, prior=prior, its=[None] * 5)
    assert [i for i, _ in got] == list(range(6, 14))
    for seed in range(2000, 2012):            # includes Haar starts
        for _, p in _run_tpe(monkeypatch, detectors=["yunet", "retinaface"], start_seed=seed):
            assert p["det"] != "haar_cascade"
            _check_round_trip(p)


def test_heldout_picks_best_tuning_config():
    import json
    import eval_heldout as eh
    root = Path(__file__).resolve().parent.parent / "results"
    for f in [*(root / "2026-12-14-b").glob("*_r*.json"), *(root / "2026-12-15-a").glob("*_r*.json")]:
        r = json.loads(f.read_text())
        text, tuned, it = eh.best_config(r)
        assert eh.pu(tuned) >= max(eh.pu(x["measured"]) for x in r["iterations"])
        if it:   # re-parsing the config gives the spec that was scored
            spec = tgp.parse_config_to_detector_spec(text)
            assert spec == {**r["iterations"][it - 1]["detector_spec"]}


class _FakeReID:
    """Identity is a pixel value; anonymizing adds a constant shift, so only an attacker that
    shifts its gallery too can match. Embedding = one-hot of the value."""
    chance, upper_bound = 0.25, 1.0

    def __init__(self):
        import numpy as np
        self.np = np
        self.items = [(f"p{i}", i, (0, 0, 10, 10), "lmk") for i in range(4) for _ in range(3)]
        self.ids = np.array([i[0] for i in self.items])
        self.uniq = sorted(set(self.ids))
        self._gallery_emb = self._embed([i[1] for i in self.items])
        g = np.array([0, 3, 6, 9])
        self._splits = [(g, np.setdiff1d(np.arange(12), g))]

    def anonymize(self, frame, box, spec):
        return frame if spec.method == "clear" else 0 if spec.method == "solid" else (frame + 1) % 4

    def _detect(self, frame):
        return (0, 0, 10, 10), "lmk"

    def _align(self, frame, lmk):
        return frame

    def _embed(self, crops):
        return self.np.eye(4)[crops]


def test_matched_gallery_attacker():
    pytest.importorskip("cv2")
    import eval_attackers as ea
    from privacy_pipeline.attacks.reid_eval import AnonSpec
    acc = lambda m: {k: v["mean"] for k, v in ea.attack(_FakeReID(), AnonSpec(m, 5))["acc"].items()}
    assert set(acc("clear").values()) == {1.0}
    assert acc("gaussian") == {"clear_redetect": 0, "clear_oracle": 0, "matched_redetect": 1, "matched_oracle": 1}
    assert set(acc("solid").values()) == {0.25}      # nothing left to match: chance, matched or not


def test_attacker_settings_cover_every_search_and_reproduce_privacy():
    pytest.importorskip("cv2")
    import json
    import eval_attackers as ea
    root = Path(__file__).resolve().parent.parent / "results"
    runs = [root / "2026-12-14-b", root / "2026-12-15-a", root / "2026-12-15-b"]
    for scale, n in ((1.0, 40 + 40 + 60), (0.3, 80)):
        todo = ea.settings(runs, scale)
        found = [s for _, ss in todo for s in ss]
        assert len(found) == n and len({s.key for s, _ in todo}) == len(todo)
        for spec, ss in todo:
            for s in ss:
                if s["best_iteration"]:
                    it = json.loads((root / s["run"] / s["file"]).read_text())["iterations"][s["best_iteration"] - 1]
                    assert it["reid"]["spec"] == {"method": spec.method, "strength": spec.strength,
                                                  "mode": spec.mode, "padding": spec.padding}
                    p = ea.privacy(it["reid"]["attack_acc"], s["recall"], 0.9925, 0.01)
                    assert abs(p - s["privacy_score"]) < 0.01


# --- 2026-12-16: attacker trained on anonymized faces of other people --------

def _toy_embeddings(np, noise, prefix, people, rng, mix):
    """Clear = identity + noise; anonymized = the same vector through a fixed linear distortion + noise."""
    d = mix.shape[0]
    ids = np.array([f"{prefix}{i:03d}" for i in range(people) for _ in range(4)])
    base = np.repeat(rng.normal(size=(people, d)), 4, 0)
    clear = base + 0.3 * rng.normal(size=base.shape)
    anon = (clear @ mix if noise < 5 else 0) + noise * rng.normal(size=base.shape) + 3.0
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    return unit(anon), unit(clear), ids


def test_trained_attacker_learns_signal_but_invents_none():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    import eval_trained_attacker as et
    rng = np.random.default_rng(0)
    mix = rng.normal(size=(32, 32)) / 32 ** 0.5
    for noise, lo, hi in ((0.3, 0.6, 1.0), (10, 0.0, 0.06)):     # 10: identity destroyed, chance = 0.02
        tr, te = _toy_embeddings(np, noise, "tr", 300, rng, mix), _toy_embeddings(np, noise, "te", 50, rng, mix)
        r = et.train_and_test(*tr, *te, et.make_splits(te[2], 5))
        assert lo <= r["trained"] <= hi, r
        assert r["chosen"] == max(r["heads"], key=lambda h: r["heads"][h]["val"])
        if noise < 5:
            assert r["trained"] > r["heads"]["raw_clear"]["mean"] + 0.3
    with pytest.raises(AssertionError):
        et.train_and_test(*tr, *tr, et.make_splits(tr[2], 1))    # test people must not be trained on


def test_train_gallery_excludes_people_and_caps_photos(tmp_path):
    pytest.importorskip("numpy")
    import tarfile
    import eval_trained_attacker as et
    src = tmp_path / "lfw"
    for name, n in (("A", 9), ("B", 2), ("C", 1), ("D", 5)):
        (src / name).mkdir(parents=True)
        for i in range(n):
            (src / name / f"{i}.jpg").write_bytes(b"x")
    with tarfile.open(tmp_path / "l.tgz", "w:gz") as t:
        t.add(src, "lfw")
    assert et.build_train_gallery(tmp_path / "l.tgz", tmp_path / "out", {"D"}) == 2
    assert {p.name: len(list(p.iterdir())) for p in (tmp_path / "out").iterdir()} == {"A": 5, "B": 2}


# --- 2026-12-18: no-search and seeded baselines (mock review 1, M3) ---------

def _fake_score(peak=60):
    """Unimodal P x U in strength, so bisect must close in on the peak."""
    def score(p):
        v = 1 - abs(p["strength"] - peak) / 200
        return {"privacy_score": v, "utility_score": 1.0, "spec": {}, "reid": {}}
    return score


def _results():
    return {"iterations": []}


def test_sweep_fixed_detector_and_budget():
    import search_baselines as sb
    pts = sb.sweep_points(10)
    assert len(pts) == 10 and len({(p["form"], p["strength"]) for p in pts}) == 10
    assert all((p["det"], p["conf"], p["pad"]) == ("retinaface", 0.5, 15) for p in pts)
    g = [p["strength"] for p in pts if p["form"] == "gaussian_relative"]
    assert g == [10, 45, 80, 115, 150]
    for p in pts:
        s = tgp.parse_config_to_detector_spec(sb.sp.text(p))
        assert s["blur_strength"] == float(p["strength"])
    assert len(sb.sweep_points(7)) == 7


def test_bisect_spends_budget_and_finds_peak():
    import search_baselines as sb
    res = _results()
    sb.run_bisect(types.SimpleNamespace(evals=10), _fake_score(60), res)
    its = res["iterations"]
    assert len(its) == 10
    g = [i["point"]["strength"] for i in its if i["point"]["form"] == "gaussian_relative"]
    assert len(g) == 5 and len(set(g)) == 5
    assert min(abs(s - 60) for s in g) <= 10       # closes in on the peak, not only the quarters
    assert [i["iteration"] for i in its] == list(range(1, 11))


def test_bisect_small_range_no_repeats():
    import search_baselines as sb
    seen = []
    sb.bisect_family("pixelate_relative", 5, lambda p: seen.append(p["strength"]) or -abs(p["strength"] - 3))
    assert len(seen) == 5 and len(set(seen)) == 5 and all(2 <= s <= 16 for s in seen)


def test_tpe_seeded_starts_with_defaults():
    pytest.importorskip("optuna")
    import search_baselines as sb
    res = _results()
    args = types.SimpleNamespace(evals=6, seed=0, start_seed=2000)
    init = _fake_score()(sb.sp.start_point(2000))
    sb.run_tpe_seeded(args, _fake_score(), res, init)
    its = res["iterations"]
    assert len(its) == 6
    assert [i["point"] for i in its[:3]] == sb.DEFAULTS
    assert [i["iteration"] for i in its] == list(range(1, 7))
