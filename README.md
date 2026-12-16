# articles-FlightDelay

Airport-day departure-delay alerts on the US DOT Bureau of Transportation Statistics (BTS) Reporting Carrier On-Time Performance release.

The decision is whether an origin-day with at least 40 operated flights will have a departure-delay rate of at least 0.25 (delays of 15 minutes or more). The comparison is an origin-hour historical rate, a logistic schedule model, histogram gradient boosting on schedule features (including scheduled turn slack), and the same boosting model plus observed inbound arrival delay. Inbound delay is used only when the previous operated leg of the same tail has already arrived at that origin at or before scheduled departure.

**Author:** Mohammad Parsa Sohrabi — oil.ms.sohrabi@gmail.com

## Quick start

```bash
pip install -r requirements.txt
pip install -e .
python3 scripts/run_all.py
python3 -m pytest -q
```

`scripts/run_all.py` tries the TranStats PREZIP months for January and July 2023. If that host returns an empty reply, it uses the public column subset of those same months at `huggingface.co/datasets/NunoBatista/bts-ontime-2022-2023` (US government public domain). The access path is recorded in `results/results.json`.

## Maturity level 5

| Claim | Evidence |
| --- | --- |
| Full public operated-flight months | Row counts in `results/results.json` |
| Late-January holdout and July external test | `temporal_holdout_january`, `external_july` |
| Named baselines and day-cluster intervals | `flight`, `differences` |
| Airport-day alert at a pre-specified 0.25 delay rate | `airport_day` |
| Leave-one-carrier-out and daily refit replay | `leave_one_carrier_out`, `operational_daily_replay` |

This is a replay on the public BTS release. It is not a live airline or airport operations-control deployment. Tail numbers are the aircraft that operated, not a published night-before plan. Cancelled and diverted flights are excluded. Shared weather can affect both legs, so the inbound-delay comparison is predictive rather than causal.

## Data

Canonical table: [BTS TranStats](https://www.transtats.bts.gov/), Reporting Carrier On-Time Performance (1987–present), months 2023-01 and 2023-07. Licence: US government public domain.
