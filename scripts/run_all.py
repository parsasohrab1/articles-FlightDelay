#!/usr/bin/env python3
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flightdelay.alerts import airport_day_alerts, alert_calibration, summarize  # noqa: E402
from flightdelay.evaluate import external_july_eval, leave_one_carrier_out, temporal_jan_eval  # noqa: E402
from flightdelay.evaluate import carrier_day_baseline_eval  # noqa: E402
from flightdelay.ingest import FEATURES, featurize, load_bts_month  # noqa: E402
from flightdelay.model import build_model  # noqa: E402
from flightdelay.operational import daily_rolling_replay  # noqa: E402


def main() -> None:
    subprocess.run([sys.executable, str(ROOT / "scripts" / "download_data.py")], check=True)
    data = ROOT / "data"
    jan_path = data / "bts_2023_01.zip"
    july_path = data / "bts_2023_07.zip"
    if not jan_path.exists():
        jan_path = data / "bts_2023_01.csv.gz"
    if not july_path.exists():
        july_path = data / "bts_2023_07.csv.gz"
    jan = load_bts_month(jan_path)
    july = load_bts_month(july_path)

    baseline = carrier_day_baseline_eval(jan)
    temporal = temporal_jan_eval(jan)
    external = external_july_eval(jan, july)
    loco = leave_one_carrier_out(jan)
    operational = daily_rolling_replay(jan, min_train_days=12)

    # alerts on last january day
    last_day = jan["FlightDate"].max().normalize()
    day_df = jan[jan["FlightDate"].dt.normalize() == last_day]
    carriers = sorted(jan["Reporting_Airline"].unique())
    origins = sorted(jan["Origin"].unique())
    train = jan[jan["FlightDate"].dt.normalize() < last_day]
    train_f = featurize(train, carriers, origins)
    day_f = featurize(day_df, carriers, origins)
    model = build_model(max_iter=70)
    model.fit(train_f[FEATURES].to_numpy(float), train_f["delayed_15"].to_numpy(int))
    proba = model.predict_proba(day_f[FEATURES].to_numpy(float))
    alerts = airport_day_alerts(day_f, proba)

    prov_path = data / "download_provenance.json"
    provenance = {}
    if prov_path.exists():
        provenance = json.loads(prov_path.read_text(encoding="utf-8"))

    results = {
        "datasets": {"jan_rows": int(len(jan)), "july_rows": int(len(july)), "provenance": provenance},
        "baseline_carrier_day_rate_jan": baseline,
        "temporal_holdout_jan": temporal,
        "external_july": external,
        "leave_one_carrier_out": {
            "n_carriers": loco["n_carriers"],
            "mean_roc_auc": loco["mean_roc_auc"],
            "per_carrier": loco["per_carrier"],
        },
        "operational_daily_replay": operational,
        "delay_alerts_last_day": {
            **summarize(alerts),
            "calibration": alert_calibration(day_f, proba, alerts),
        },
        "maturity_level": 5,
        "maturity_scope": (
            "Maturity level 5: departure delay (>15 min) classification validated on full BTS "
            "On-Time Performance months Jan and Jul 2023 with temporal day holdout within "
            "January, independent July season external test, leave-one-carrier-out checks, "
            "carrier-day-rate baseline comparison, airport-day alert replay, and daily rolling "
            "operational replay with latency/drift/failure reporting. Not demonstrated: airline "
            "operations control integration or live FAA SWIM feeds."
        ),
    }

    out_dir = ROOT / "results"
    fig_dir = ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    def _json_default(obj):
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        raise TypeError(f"not serializable: {type(obj)}")

    (out_dir / "results.json").write_text(
        json.dumps(results, indent=2, default=_json_default), encoding="utf-8"
    )

    rates = jan.groupby(jan["FlightDate"].dt.day)["delayed_15"].mean()
    plt.figure(figsize=(8, 3))
    plt.plot(rates.index, rates.values)
    plt.xlabel("day of month")
    plt.ylabel("delay rate (>15m)")
    plt.title("BTS Jan 2023 daily delay rate")
    plt.tight_layout()
    plt.savefig(fig_dir / "jan_delay_rate.png", dpi=120)
    plt.close()

    print(json.dumps({k: v for k, v in results.items() if k != "leave_one_carrier_out"}, indent=2))


if __name__ == "__main__":
    main()