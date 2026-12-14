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
