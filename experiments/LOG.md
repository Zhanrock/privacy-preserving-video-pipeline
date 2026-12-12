# Experiment log

One entry per run, newest at the bottom. Each run is a `run/<id>` branch; its
results land in `results/<id>/` on that branch (`status.md`, `summary.md`,
per-run JSONs, `run-logs/`). Rules for every change: same evaluation budget for
every method, never weaken the random-search baseline, never change scoring to
favour TextGrad. If scoring or budget changes, rerun the baseline too.

## 2026-12-12-a — original TextGrad loop vs random search
- 10 evals, 3 repeats, face scale 1.0 and 0.3, 40 WiderFace images, 100 LFW ids.
- Best P×U: scale 1.0 TextGrad 0.135 ± 0.096 vs random 0.450 ± 0.093; scale 0.3 0.484 ± 0.108 vs 0.490 ± 0.043.
- Why it lost: the variable was the whole pipeline text and the loss a GDPR critique, so the LLM wrote
  compliance YAML; the parser read stray numbers (kernel 2–10 px, confidence 0.03, "45% of face width"
  read as 45 pixelate blocks). It flip-flopped between pixelate-25 (utility 0) and gaussian-31 (privacy 0)
  and repeated configs.

## 2026-12-12-b — compact TextGrad (5 knobs, P×U objective, full score history) vs random
- Same settings as run a. Result: pending.
- Added 2026-12-12: per-job API cap (PRIVGRAD_MAX_USD, default $0.25) and api_usage in every TextGrad result; total budget in experiments/budget.json ($4, account had ~$5).
- 2026-12-12 22:47: balance $12.22 after a $10 top-up, so run a cost ~$2.78 (~$0.46 per original TextGrad job). Budget raised to $14 total (keeps ~$1 margin); per-job cap raised to $0.40 so a job is not cut off mid-run.
