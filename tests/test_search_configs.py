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
