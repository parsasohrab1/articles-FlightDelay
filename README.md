# articles-FlightDelay

Departure delay (>15 min) prediction on U.S. DOT BTS On-Time Performance public releases.

**Author:** Mohammad Parsa Sohrabi — oil.ms.sohrabi@gmail.com

## Quick start

```bash
pip install -r requirements.txt
pip install -e .
python3 scripts/run_all.py
python3 -m pytest -q
```

## Data

| File | Source |
|------|--------|
| `data/bts_2023_01.zip` or `data/bts_2023_01.csv.gz` | [BTS Transtats PREZIP 2023_1](https://www.transtats.bts.gov/) or [Hugging Face mirror](https://huggingface.co/datasets/NunoBatista/bts-ontime-2022-2023) |
| `data/bts_2023_07.zip` or `data/bts_2023_07.csv.gz` | BTS 2023_7 or same mirror |

`scripts/download_data.py` tries BTS PREZIP first, then the public-domain Hugging Face copy of the same monthly files.

## Maturity level 5 evidence

| Claim | Evidence |
|-------|----------|
| Full public OTP months ingested | Row counts in `results/results.json` |
| Temporal holdout (Jan early→late days) | `temporal_holdout_jan` |
| Independent calendar external (July) | `external_july` |
| Leave-one-carrier-out | `leave_one_carrier_out` |
| Baseline: carrier×origin×weekday rate | `baseline_carrier_day_rate_jan` |
| Daily operational replay + alerts | `operational_daily_replay`, `delay_alerts_last_day` |
| One-command reproducibility | `scripts/run_all.py` |

**Maturity level 5 statement:** Validated on real BTS OTP with temporal, carrier-held-out, and cross-season external tests plus daily rolling replay and airport-day delay alerts. Not demonstrated: airline operations control integration or live FAA SWIM feeds.