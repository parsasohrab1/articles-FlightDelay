"""Daily rolling replay on January with latency and drift reporting."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from flightdelay.alerts import airport_day_alerts
from flightdelay.ingest import FEATURES, featurize
from flightdelay.model import build_model


def daily_rolling_replay(jan: pd.DataFrame, min_train_days: int = 10) -> dict[str, Any]:
    days = sorted(jan["FlightDate"].dt.normalize().unique())
    carriers = sorted(jan["Reporting_Airline"].unique())
    origins = sorted(jan["Origin"].unique())
    latencies: list[float] = []
    aucs: list[float] = []
    delay_rates: list[float] = []
    alert_count = 0
    airport_alert_days = 0
    failures = 0

    start = max(min_train_days, len(days) - 14)
    for i in range(start, len(days)):
        train = jan[jan["FlightDate"].dt.normalize() < days[i]]
        test = jan[jan["FlightDate"].dt.normalize() == days[i]]
        if len(test) < 100:
            continue
        t0 = time.perf_counter()
        try:
            train_f = featurize(train, carriers, origins)
            test_f = featurize(test, carriers, origins)
            model = build_model(max_iter=40)
            X_tr = train_f[FEATURES].to_numpy(dtype=float)
            y_tr = train_f["delayed_15"].to_numpy(int)
            model.fit(X_tr, y_tr)
            X_te = test_f[FEATURES].to_numpy(dtype=float)
            y_te = test_f["delayed_15"].to_numpy(int)
            m = model.evaluate(X_te, y_te)
            proba = model.predict_proba(X_te)
            alerts = airport_day_alerts(test_f, proba)
            airport_alert_days += len(alerts)
        except Exception:
            failures += 1
            continue
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if not np.isnan(m["roc_auc"]):
            aucs.append(m["roc_auc"])
        rate = float(np.mean(y_te))
        delay_rates.append(rate)
        if rate > 0.35 and m["roc_auc"] < 0.55:
            alert_count += 1

    drift = float(np.std(delay_rates[-7:])) if len(delay_rates) >= 7 else float("nan")
    return {
        "replay_days": len(latencies),
        "mean_latency_ms": float(np.mean(latencies)) if latencies else float("nan"),
        "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies else float("nan"),
        "mean_daily_roc_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "delay_rate_drift_std_last_week": drift,
        "high_delay_low_skill_alerts": alert_count,
        "airport_day_alerts_emitted": airport_alert_days,
        "fit_failures": failures,
    }