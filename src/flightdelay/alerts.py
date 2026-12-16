"""Delay risk alerts from model scores and operational thresholds."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np


@dataclass
class DelayAlert:
    day: str
    airport: str
    predicted_delay_rate: float
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def airport_day_alerts(
    df_day,
    proba: np.ndarray,
    threshold: float = 0.45,
    min_flights: int = 20,
) -> list[DelayAlert]:
    out: list[DelayAlert] = []
    tmp = df_day.copy()
    tmp["proba"] = proba
    for origin, g in tmp.groupby("Origin"):
        if len(g) < min_flights:
            continue
        rate = float(g["proba"].mean())
        if rate >= threshold:
            day = str(g["FlightDate"].iloc[0].date())
            out.append(
                DelayAlert(
                    day=day,
                    airport=str(origin),
                    predicted_delay_rate=rate,
                    message=f"elevated predicted delay risk {rate:.2f} at {origin} on {day}",
                )
            )
    return out


def summarize(alerts: list[DelayAlert]) -> dict[str, Any]:
    return {"count": len(alerts), "samples": [a.to_dict() for a in alerts[:15]]}


def alert_calibration(df_day, proba: np.ndarray, alerts: list[DelayAlert]) -> dict[str, Any]:
    """Compare alerted airport-days to realized mean delay label on that day."""
    if not alerts:
        return {"alerted_airports": 0, "mean_realized_delay_rate_alerted": None}
    tmp = df_day.copy()
    tmp["proba"] = proba
    tmp["delayed_15"] = tmp["delayed_15"].astype(int)
    flagged = {a.airport for a in alerts}
    sub = tmp[tmp["Origin"].isin(flagged)]
    by_air = sub.groupby("Origin").agg(
        realized_rate=("delayed_15", "mean"),
        n_flights=("delayed_15", "count"),
    )
    return {
        "alerted_airports": len(flagged),
        "mean_realized_delay_rate_alerted": float(by_air["realized_rate"].mean()),
        "min_realized_rate_alerted": float(by_air["realized_rate"].min()),
        "airports": by_air.reset_index().to_dict(orient="records")[:10],
    }