"""
search_space.py -- the continuous knob space the LLM loops are allowed to use
=============================================================================
Imported by search_baselines.py (random_matched, tpe) and opro_search.py.

Why it exists: run 2026-12-12-b compared textgrad_compact against
random_search_baseline.py, but the two did not search the same space. The
LLM may write any value in the ranges below (e.g. 4 px pixelation blocks,
a 23 px gaussian kernel, 70% of face width); random search only drew from a
coarse list (blocks >= 8 px, kernels 15/31/45/75/101/151, 30/50/75/100%).
The best TextGrad points at 29 px faces lie outside that list. So any
"TextGrad beats random" claim must hold against baselines that draw from
exactly this space. The ranges here are copied from textgrad_compact.SPACE.
"""

from __future__ import annotations

import random

import random_search_baseline as rsb

DETECTORS = list(rsb.DETECTORS)                    # haar_cascade, yunet, retinaface
CONF_RANGE = (0.3, 0.9)
PAD_RANGE = (0, 30)
# (method, mode) -> integer range of the strength value, as textgrad_compact.SPACE states it
FORMS = {
    ("gaussian", "absolute"): (3, 151),            # kernel K px, odd
    ("gaussian", "relative"): (10, 150),           # kernel P% of face width
    ("pixelate", "absolute"): (2, 40),             # block B px
    ("pixelate", "relative"): (2, 16),             # N blocks across the face
    ("solid", "absolute"): (0, 0),
}
FORM_NAMES = [f"{m}_{mode}" for m, mode in FORMS]


def form_of(name: str):
    m, mode = name.split("_")
    return m, mode


def text(p: dict) -> str:
    """Config text for a point {det, conf, pad, form, strength}."""
    m, mode = form_of(p["form"])
    return rsb.config_text(p["det"], p["conf"], p["pad"], m, mode, p["strength"])


def sample(rng: random.Random) -> dict:
    """Uniform over detectors, forms and each range (kernel sizes odd)."""
    form = rng.choice(FORM_NAMES)
    lo, hi = FORMS[form_of(form)]
    s = rng.randint(lo, hi)
    if form == "gaussian_absolute" and s % 2 == 0:
        s += 1 if s < hi else -1
    return {"det": rng.choice(DETECTORS), "conf": round(rng.uniform(*CONF_RANGE), 2),
            "pad": rng.randint(*PAD_RANGE), "form": form, "strength": s}


INITIAL = {"det": "haar_cascade", "conf": 0.6, "pad": 10, "form": "gaussian_absolute", "strength": 31}


def start_point(seed):
    """Starting configuration of a search. None: the shared INITIAL (runs up to 2026-12-13-b).
    An integer: a uniform draw from the space with that seed, identical for every method, so a
    plan's repeat r can start every method from the same random point (added 2026-12-14: OPRO
    is near-deterministic from a fixed start, so its repeats had no real variance).
    Solid fill is skipped as a start: its config text has no strength line, and the TextGrad
    variable keeps the start's line layout, so a solid start would handicap that one method."""
    if seed is None:
        return dict(INITIAL)
    rng = random.Random(seed)
    while True:
        p = sample(rng)
        if p["form"] != "solid_absolute":
            return p
