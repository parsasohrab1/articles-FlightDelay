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