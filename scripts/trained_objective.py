"""
trained_objective.py -- the search verifier with an attacker trained on anonymized faces
=======================================================================================
Used by search_baselines.py and opro_search.py with --attacker trained.

Run 2026-12-16-b met its pre-set rule for changing the objective: the trained attacker
lowers P x U of the tuned 96 px configurations by 0.137 on average (rule: more than 0.10).
So every evaluation here also anonymizes photos of other LFW people with the candidate
setting, fits the LDA head of eval_trained_attacker.py on them, and charges the BETTER of
the plain and the trained attacker (the adversary picks its tool). Everything else,
including utility and recall, is the old verifier's. Head hyper-parameters are fixed.
The training people are in neither the tuning nor the held-out gallery.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from eval_trained_attacker import build_train_gallery, embed_anon, fit, top1
from privacy_pipeline.attacks.reid_eval import AnonSpec, ReIDEvaluator

HEAD = ("lda_both", (256, 1.0))


class _Faces(ReIDEvaluator):
    def evaluate(self, spec):
        return {"attack_acc": float("nan")}


class TrainedReID(ReIDEvaluator):
    def __init__(self, gallery, yunet, lfw: Path, exclude: Path, n_people=500, per_person=2, scale=1.0, **kw):
        self._train = None                       # the parent constructor calls evaluate(clear)
        super().__init__(gallery, yunet, scale=scale, oracle=False, **kw)
        names = {p.name for g in (gallery, exclude) for p in Path(g).iterdir() if p.is_dir()}
        folder = Path(tempfile.mkdtemp()) / "train"
        build_train_gallery(lfw, folder, names, min_photos=per_person, cap=per_person)
        people = sorted(p for p in folder.iterdir())
        chosen = set(np.random.default_rng(0).permutation([p.name for p in people])[:n_people])
        sub = Path(tempfile.mkdtemp()) / "sub"
        sub.mkdir(parents=True)
        for p in people:
            if p.name in chosen:
                p.rename(sub / p.name)
        t = _Faces(sub, yunet, scale=scale, oracle=False)
        self._keep = np.isin(t.ids, [u for u in t.uniq if (t.ids == u).sum() >= 2])
        assert not set(t.ids) & set(self.ids)
        self._train = t
        self._cache.clear()

    def evaluate(self, spec: AnonSpec) -> dict:
        if spec.key in self._cache:
            return self._cache[spec.key]
        r = dict(super().evaluate(spec))
        if self._train is None or spec.method == "clear":
            return r
        t, k = self._train, self._keep
        a_tr, _ = embed_anon(t, spec)
        a_te, _ = embed_anon(self, spec)
        head = fit(*HEAD, a_tr[k], t._gallery_emb[k].astype(np.float64), t.ids[k])
        s = top1(head, a_te, self._gallery_emb.astype(np.float64), self.ids, self._splits)
        r["attack_acc_plain"], r["attack_acc_trained"] = r["attack_acc"], float(np.mean(s))
        r["attack_acc"] = max(r["attack_acc_plain"], r["attack_acc_trained"])
        r["privacy"] = float(min(1, max(0, 1 - (r["attack_acc"] - self.chance) / max(self.upper_bound - self.chance, 1e-6))))
        self._cache[spec.key] = r
        return r


def make_reid(args, yunet: Path):
    """The verifier a search asks for: args.attacker is "plain" (default) or "trained"."""
    if getattr(args, "attacker", "plain") == "trained":
        return TrainedReID(args.reid_gallery, yunet, args.lfw, args.exclude_gallery, scale=args.reid_scale)
    return ReIDEvaluator(args.reid_gallery, yunet, scale=args.reid_scale, oracle=False)


def add_args(ap) -> None:
    ap.add_argument("--attacker", choices=["plain", "trained"], default="plain")
    ap.add_argument("--lfw", type=Path, default=Path("/tmp/dl/lfw-funneled.tgz"))
    ap.add_argument("--exclude-gallery", type=Path, default=Path("data/reid_gallery_heldout"))
