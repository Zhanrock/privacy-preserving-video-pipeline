# Artifact: re-identification audit of face anonymization

Pipeline, attackers, searchers, raw results and analysis for the paper. Everything runs on CPU.

## Where things are

| Path | What |
|---|---|
| `src/` | the anonymization pipeline: detectors, blur, pixelation, masks |
| `scripts/eval_*.py` | the attackers and measurements (one file each, described at the top) |
| `scripts/*search*.py`, `scripts/textgrad_*.py` | the searchers |
| `scripts/analyze_<id>.py` | the analysis of run `<id>`; the registered rule is in the header |
| `experiments/LOG.md` | one entry per run: rule and expectation written before it, results after it, corrections |
| `experiments/run_one.sh` | the exact command of every run |
| `results/<id>/` | raw JSON of every job, the plan and the job logs |

## Check the numbers (minutes, no data set needed)

```
pip install -r experiments/requirements.txt pytest
python scripts/analyze_<id>.py results
python -m pytest -q tests/unit
```

| Topic in the paper | Run ids | Analysis |
|---|---|---|
| audit of 18 settings, linear head | 16-a, 16-b | tables in `LOG.md`, `results/2026-12-16-*/analysis.md` |
| 1,680 people, three recognizers | 17-a, 17-b, 17-c, 18-b | `analyze_scaled.py`, `analyze_17c.py`, `analyze_18b.py` |
| search without a model, seeded baselines | 18-a, 18-b | `analyze_18b.py` |
| detector recall on small faces | 19-a | `analyze_19a.py` |
| cost to person detection | 19-b, 20-a, 25-a | `analyze_19b.py`, `analyze_20a.py`, `analyze_25a.py` |
| cap on re-identification, grid of settings | 21-a, 21-b, 23-a, 30-f, 30-g | `analyze_21a.py`, `analyze_21b.py`, `analyze_23a.py`, `analyze_30f.py` |
| fine-tuned recognizers | 25-b, 29-a, 29-b, 29-c | the scripts of the same id |
| other published anonymizers | 26-a | `analyze_26a.py` |
| semi-transparent masks, compression | 29-b, 29-c, 29-d | the scripts of the same id |
| restoring attacker | 29-d, 29-e, 29-f, 30-a | the scripts of the same id |
| average head, margins, what surrounds the mask | 30-b, 30-c | the scripts of the same id |
| surveillance video | 17-c, 20-b, 24-a, 30-c, 30-d, 30-e, 30-h | the scripts of the same id |
| second portal, fine-tuned attacker on DeepPrivacy2 | 2027-01-01-a | `analyze_0101a.py` |
| restoring plus fine-tuning, whole person covered | 2027-01-01-b | `analyze_0101b.py` |
| person networks trained on covered footage | 2027-01-01-d | `analyze_0101c.py` |
| tracking and counting | 30-i | `analyze_30i.py` |
| person re-identification, published restorer, DeepPrivacy2 | 31-a to 31-g | `analyze_31a.py`, `analyze_31c.py`, `analyze_31e.py`, `analyze_31f.py` |

Ids are short for `2026-12-<id>`. Some jobs of 31-b, 31-d, 31-e and 31-f were cut by a time limit or hung; 31-g completes them.

## Repeat a run

`scripts/fetch_data.sh`, `fetch_heldout.sh`, `fetch_scaled.sh` and `fetch_third_party.sh` download the data sets and public models from their owners. We do not redistribute them.
`experiments/run_one.sh` then runs one job. Only the language-model searchers need an API key; their replies are stored in the results.

## Names

Terms that identify the authors are replaced in this copy, also inside variable names, so a script that uses such a variable may need it set by hand.
