"""Airport-day departure-delay alert comparison on two BTS months."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from flightdelay.ingest import apply_category_maps, attach_turn_features, fit_category_maps
from flightdelay.model import (
    INBOUND_FEATURES,
    SCHEDULE_FEATURES,
    fit_hgb,
    fit_logistic,
    fit_origin_hour,
    predict_origin_hour,
)

EVENT_RATE = 0.25
MIN_FLIGHTS = 40
MODEL_NAMES = ("origin_hour_rate", "logistic_schedule", "hgb_schedule", "hgb_inbound")

INBOUND_BINS = (
    ("early", -10_000, 0),
    ("0_to_15", 0, 15),
    ("15_to_45", 15, 45),
    ("45_to_90", 45, 90),
    ("90_or_more", 90, 10_000),
)
SLACK_BINS = (
    ("20_to_45", 20, 45),
    ("45_to_75", 45, 75),
    ("75_to_120", 75, 120),
    ("120_to_720", 120, 720),
)


def _flight_metrics(y: np.ndarray, proba: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= 0.5).astype(int)
    positive = float(np.mean(y))
    out: dict[str, Any] = {
        "n": int(len(y)),
        "positive_rate": positive,
        "accuracy_at_0_5": float(np.mean(pred == y)),
        "majority_class_accuracy": float(1.0 - positive) if positive <= 0.5 else positive,
        "brier": float(brier_score_loss(y, proba)),
    }
    if y.min() == y.max():
        out["roc_auc"] = None
        out["average_precision"] = None
    else:
        out["roc_auc"] = float(roc_auc_score(y, proba))
        out["average_precision"] = float(average_precision_score(y, proba))
    return out


def _operating(predicted: np.ndarray, realized: np.ndarray, threshold: float) -> dict[str, Any]:
    event = realized >= threshold
    alert = predicted >= threshold
    tp = int(np.sum(alert & event))
    fp = int(np.sum(alert & ~event))
    fn = int(np.sum(~alert & event))
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "n_alerts": tp + fp,
        "n_events": int(np.sum(event)),
        "n_airport_days": int(len(realized)),
    }


def airport_day_table(df: pd.DataFrame, proba: np.ndarray, min_flights: int) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "day": pd.to_datetime(df["FlightDate"]).dt.normalize().to_numpy(),
            "origin": df["Origin"].to_numpy(),
            "y": df["delayed_15"].to_numpy(dtype=float),
            "p": np.asarray(proba, dtype=float),
        }
    )
    grouped = frame.groupby(["day", "origin"], sort=False)
    table = grouped.agg(n=("y", "size"), realized=("y", "mean"), predicted=("p", "mean")).reset_index()
    return table.loc[table["n"] >= min_flights].reset_index(drop=True)


def _groups(day_values: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(day_values, kind="mergesort")
    sorted_days = day_values[order]
    if len(sorted_days) == 0:
        return []
    cuts = np.flatnonzero(sorted_days[1:] != sorted_days[:-1]) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(sorted_days)]
    return [order[start:end] for start, end in zip(starts, ends)]


def _ci(values: list[float]) -> list[float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=float)
    return [float(np.percentile(array, 2.5)), float(np.percentile(array, 97.5))]


def _p_two_sided(diffs: list[float]) -> dict[str, Any]:
    array = np.asarray(diffs, dtype=float)
    if len(array) == 0:
        return {"n_boot": 0, "n_le_0": 0, "n_ge_0": 0, "p_two_sided": None}
    n_le = int(np.sum(array <= 0))
    n_ge = int(np.sum(array >= 0))
    p_value = min(1.0, 2.0 * min(n_le, n_ge) / len(array))
    return {"n_boot": int(len(array)), "n_le_0": n_le, "n_ge_0": n_ge, "p_two_sided": float(p_value)}


def _safe_ap(y: np.ndarray, score: np.ndarray) -> float | None:
    if len(y) == 0 or np.unique(y).size < 2:
        return None
    return float(average_precision_score(y, score))


def _safe_auc(y: np.ndarray, score: np.ndarray) -> float | None:
    if len(y) == 0 or np.unique(y).size < 2:
        return None
    return float(roc_auc_score(y, score))


def _spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 3 or np.unique(left).size < 2 or np.unique(right).size < 2:
        return None
    rank_left = pd.Series(left).rank().to_numpy()
    rank_right = pd.Series(right).rank().to_numpy()
    corr = np.corrcoef(rank_left, rank_right)[0, 1]
    if np.isnan(corr):
        return None
    return float(corr)


def _calibration(table: pd.DataFrame, bins: int = 8) -> list[dict[str, Any]]:
    if len(table) < bins:
        return []
    try:
        labels = pd.qcut(table["predicted"], q=bins, duplicates="drop")
    except ValueError:
        return []
    rows = []
    for label, part in table.groupby(labels, observed=True):
        rows.append(
            {
                "bin": str(label),
                "n": int(len(part)),
                "predicted_mean": float(part["predicted"].mean()),
                "realized_mean": float(part["realized"].mean()),
            }
        )
    return rows


def _bin_table(df: pd.DataFrame, column: str, bins: tuple[tuple[str, float, float], ...]) -> list[dict[str, Any]]:
    rows = []
    values = df[column]
    for name, low, high in bins:
        part = df.loc[values.ge(low) & values.lt(high)]
        if name == bins[-1][0]:
            part = df.loc[values.ge(low) & values.le(high)]
        rows.append(
            {
                "bin": name,
                "n": int(len(part)),
                "outbound_delay_rate": None if part.empty else float(part["delayed_15"].mean()),
                "mean_dep_delay_min": None if part.empty else float(part["DepDelay"].mean()),
            }
        )
    return rows


def mechanism_report(df: pd.DataFrame) -> dict[str, Any]:
    observed = df.loc[df["inbound_arr_delay_min"].notna()]
    unlinked = df.loc[df["inbound_arr_delay_min"].isna()]
    return {
        "inbound_delay_bins": _bin_table(observed, "inbound_arr_delay_min", INBOUND_BINS),
        "scheduled_slack_bins": _bin_table(df.loc[df["scheduled_turn_slack_min"].notna()], "scheduled_turn_slack_min", SLACK_BINS),
        "no_observed_inbound": {
            "n": int(len(unlinked)),
            "outbound_delay_rate": None if unlinked.empty else float(unlinked["delayed_15"].mean()),
        },
        "note": "Descriptive association on operated flights. Not a test-set score.",
    }


def population_summary(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "rows": int(len(df)),
        "delay_rate_ge_15": float(df["delayed_15"].mean()),
        "mean_dep_delay_min": float(df["DepDelay"].mean()),
        "scheduled_turn_share": float(df["scheduled_turn_slack_min"].notna().mean()),
        "observed_inbound_share": float(df["inbound_arr_delay_min"].notna().mean()),
        "origins": int(df["Origin"].nunique()),
        "carriers": int(df["Reporting_Airline"].nunique()),
        "days": int(df["FlightDate"].dt.normalize().nunique()),
    }


def _score_models(
    train: pd.DataFrame,
    test: pd.DataFrame,
    max_iter: int,
    which: tuple[str, ...] = MODEL_NAMES,
) -> dict[str, np.ndarray]:
    maps = fit_category_maps(train)
    train_x = apply_category_maps(train, maps)
    test_x = apply_category_maps(test, maps)
    scores: dict[str, np.ndarray] = {}
    if "origin_hour_rate" in which:
        table, global_rate = fit_origin_hour(train_x)
        scores["origin_hour_rate"] = predict_origin_hour(test_x, table, global_rate)
    if "logistic_schedule" in which:
        scores["logistic_schedule"] = fit_logistic(train_x, test_x)
    if "hgb_schedule" in which:
        scores["hgb_schedule"] = fit_hgb(train_x, test_x, SCHEDULE_FEATURES, max_iter)
    if "hgb_inbound" in which:
        scores["hgb_inbound"] = fit_hgb(train_x, test_x, INBOUND_FEATURES, max_iter)
    return scores


def _point_airport(table: pd.DataFrame, train_p80: float) -> dict[str, Any]:
    predicted = table["predicted"].to_numpy(dtype=float)
    realized = table["realized"].to_numpy(dtype=float)
    event = (realized >= EVENT_RATE).astype(int)
    rule = _operating(predicted, realized, EVENT_RATE)
    relative = _operating(predicted, realized, train_p80)
    return {
        "n_airport_days": int(len(table)),
        "event_rate_at_0_25": float(np.mean(event)) if len(event) else None,
        "always_alert_precision_at_0_25": float(np.mean(event)) if len(event) else None,
        "spearman_predicted_vs_realized": _spearman(predicted, realized),
        "average_precision_event_0_25": _safe_ap(event, predicted),
        "rule_0_25": rule,
        "rule_train_p80": relative,
        "calibration_bins": _calibration(table),
    }


def _bootstrap(
    test: pd.DataFrame,
    scores: dict[str, np.ndarray],
    airport: dict[str, pd.DataFrame],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    y = test["delayed_15"].to_numpy(dtype=int)
    day_text = pd.to_datetime(test["FlightDate"]).dt.strftime("%Y-%m-%d").to_numpy()
    flight_groups = _groups(day_text)
    day_labels = np.array([day_text[group[0]] for group in flight_groups])
    airport_by_day: dict[str, dict[str, pd.DataFrame]] = {}
    for name, table in airport.items():
        keyed = table.copy()
        keyed["day_text"] = pd.to_datetime(keyed["day"]).dt.strftime("%Y-%m-%d")
        airport_by_day[name] = {day: part for day, part in keyed.groupby("day_text", sort=False)}
    rng = np.random.default_rng(seed)
    draws = {
        name: {"roc_auc": [], "average_precision": [], "ap_airport": [], "precision": [], "recall": []}
        for name in MODEL_NAMES
    }
    n_days = len(flight_groups)
    for _ in range(n_boot):
        chosen = rng.integers(0, n_days, size=n_days)
        idx = np.concatenate([flight_groups[i] for i in chosen])
        yb = y[idx]
        flight_ok = np.unique(yb).size > 1
        selected = day_labels[chosen]
        for name in MODEL_NAMES:
            if flight_ok:
                proba = scores[name][idx]
                auc = _safe_auc(yb, proba)
                ap = _safe_ap(yb, proba)
                if auc is not None:
                    draws[name]["roc_auc"].append(auc)
                if ap is not None:
                    draws[name]["average_precision"].append(ap)
            copies = [airport_by_day[name][day] for day in selected if day in airport_by_day[name]]
            if not copies:
                continue
            sample = pd.concat(copies, ignore_index=True)
            event = (sample["realized"].to_numpy() >= EVENT_RATE).astype(int)
            ap_day = _safe_ap(event, sample["predicted"].to_numpy(dtype=float))
            if ap_day is not None:
                draws[name]["ap_airport"].append(ap_day)
            rule = _operating(
                sample["predicted"].to_numpy(dtype=float),
                sample["realized"].to_numpy(dtype=float),
                EVENT_RATE,
            )
            if rule["precision"] is not None:
                draws[name]["precision"].append(rule["precision"])
            if rule["recall"] is not None:
                draws[name]["recall"].append(rule["recall"])
    return draws


def _diff_block(left: list[float], right: list[float], point: float | None) -> dict[str, Any]:
    n = min(len(left), len(right))
    diffs = [left[i] - right[i] for i in range(n)]
    return {"estimate": point, "ci95": _ci(diffs), **_p_two_sided(diffs)}


def evaluate_split(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    max_iter: int,
    n_boot: int,
    min_flights: int,
    seed: int,
    train_days: list[str],
    test_days: list[str],
) -> dict[str, Any]:
    scores = _score_models(train, test, max_iter)
    y = test["delayed_15"].to_numpy(dtype=int)
    airport = {name: airport_day_table(test, scores[name], min_flights) for name in MODEL_NAMES}
    # Train-set airport days use realized rates only. The cutoff does not use test labels.
    train_days_frame = train.copy()
    train_realized = (
        train_days_frame.assign(day=train_days_frame["FlightDate"].dt.normalize())
        .groupby(["day", "Origin"], sort=False)["delayed_15"]
        .agg(n="size", realized="mean")
        .reset_index()
    )
    train_realized = train_realized.loc[train_realized["n"] >= min_flights, "realized"]
    train_p80 = float(np.quantile(train_realized, 0.80)) if len(train_realized) else EVENT_RATE
    flight = {name: _flight_metrics(y, scores[name]) for name in MODEL_NAMES}
    airport_point = {name: _point_airport(airport[name], train_p80) for name in MODEL_NAMES}
    draws = _bootstrap(test, scores, airport, n_boot, seed)
    for name in MODEL_NAMES:
        flight[name]["roc_auc_ci95"] = _ci(draws[name]["roc_auc"])
        flight[name]["average_precision_ci95"] = _ci(draws[name]["average_precision"])
        airport_point[name]["average_precision_event_0_25_ci95"] = _ci(draws[name]["ap_airport"])
        airport_point[name]["rule_0_25"]["precision_ci95"] = _ci(draws[name]["precision"])
        airport_point[name]["rule_0_25"]["recall_ci95"] = _ci(draws[name]["recall"])

    def pair(metric_draws: str, point_left: float | None, point_right: float | None) -> dict[str, Any]:
        return _diff_block(draws["hgb_inbound"][metric_draws], draws["hgb_schedule"][metric_draws], None if point_left is None or point_right is None else point_left - point_right)

    differences = {
        "hgb_inbound_minus_hgb_schedule": {
            "roc_auc": pair("roc_auc", flight["hgb_inbound"]["roc_auc"], flight["hgb_schedule"]["roc_auc"]),
            "average_precision": pair(
                "average_precision",
                flight["hgb_inbound"]["average_precision"],
                flight["hgb_schedule"]["average_precision"],
            ),
            "airport_average_precision_event_0_25": pair(
                "ap_airport",
                airport_point["hgb_inbound"]["average_precision_event_0_25"],
                airport_point["hgb_schedule"]["average_precision_event_0_25"],
            ),
            "airport_precision_at_0_25": pair(
                "precision",
                airport_point["hgb_inbound"]["rule_0_25"]["precision"],
                airport_point["hgb_schedule"]["rule_0_25"]["precision"],
            ),
        },
        "hgb_schedule_minus_origin_hour_rate": {
            "roc_auc": _diff_block(
                draws["hgb_schedule"]["roc_auc"],
                draws["origin_hour_rate"]["roc_auc"],
                None
                if flight["hgb_schedule"]["roc_auc"] is None or flight["origin_hour_rate"]["roc_auc"] is None
                else flight["hgb_schedule"]["roc_auc"] - flight["origin_hour_rate"]["roc_auc"],
            )
        },
    }
    return {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_days": train_days,
        "test_days": test_days,
        "train_airport_day_realized_p80": train_p80,
        "flight": flight,
        "airport_day": airport_point,
        "differences": differences,
        "bootstrap": {"n_requested": n_boot, "cluster": "calendar day", "models_not_refit": True},
    }


def _date_strings(df: pd.DataFrame) -> list[str]:
    days = pd.to_datetime(df["FlightDate"]).dt.normalize().unique()
    return sorted(str(pd.Timestamp(value).date()) for value in days)


def _day_lists(df: pd.DataFrame, train_frac: float = 0.7) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    days = np.array(sorted(df["FlightDate"].dt.normalize().unique()))
    cut = int(len(days) * train_frac)
    cut = min(max(cut, 1), len(days) - 1)
    train_days = set(days[:cut])
    test_days = set(days[cut:])
    stamp = df["FlightDate"].dt.normalize()
    train = df.loc[stamp.isin(train_days)].copy()
    test = df.loc[stamp.isin(test_days)].copy()
    as_text = lambda values: [str(pd.Timestamp(value).date()) for value in values]
    return train, test, as_text(days[:cut]), as_text(days[cut:])


def leave_one_carrier_out(jan: pd.DataFrame, *, max_iter: int, n_carriers: int, min_rows: int) -> dict[str, Any]:
    counts = jan["Reporting_Airline"].value_counts()
    held = [carrier for carrier, n in counts.items() if n >= min_rows][:n_carriers]
    rows = []
    for carrier in held:
        train = jan.loc[jan["Reporting_Airline"] != carrier]
        test = jan.loc[jan["Reporting_Airline"] == carrier]
        if test["delayed_15"].nunique() < 2 or train["delayed_15"].nunique() < 2:
            continue
        scores = _score_models(
            train,
            test,
            max_iter,
            which=("origin_hour_rate", "hgb_schedule", "hgb_inbound"),
        )
        y = test["delayed_15"].to_numpy(dtype=int)
        rows.append(
            {
                "held_carrier": str(carrier),
                "n_test": int(len(test)),
                "positive_rate": float(np.mean(y)),
                "roc_auc_origin_hour": _safe_auc(y, scores["origin_hour_rate"]),
                "roc_auc_hgb_schedule": _safe_auc(y, scores["hgb_schedule"]),
                "roc_auc_hgb_inbound": _safe_auc(y, scores["hgb_inbound"]),
            }
        )
    def mean_of(key: str) -> float | None:
        values = [row[key] for row in rows if row[key] is not None]
        return float(np.mean(values)) if values else None
    return {
        "n_carriers": len(rows),
        "min_rows": min_rows,
        "max_iter": max_iter,
        "mean_roc_auc_origin_hour": mean_of("roc_auc_origin_hour"),
        "mean_roc_auc_hgb_schedule": mean_of("roc_auc_hgb_schedule"),
        "mean_roc_auc_hgb_inbound": mean_of("roc_auc_hgb_inbound"),
        "per_carrier": rows,
    }


def daily_replay(jan: pd.DataFrame, *, max_iter: int, replay_days: int, min_test: int = 100) -> dict[str, Any]:
    import time

    days = list(sorted(jan["FlightDate"].dt.normalize().unique()))
    start = max(1, len(days) - replay_days)
    per_day = []
    failures = 0
    for index in range(start, len(days)):
        train = jan.loc[jan["FlightDate"].dt.normalize() < days[index]]
        test = jan.loc[jan["FlightDate"].dt.normalize() == days[index]]
        if len(test) < min_test or train["delayed_15"].nunique() < 2 or test["delayed_15"].nunique() < 2:
            continue
        started = time.perf_counter()
        try:
            scores = _score_models(train, test, max_iter, which=("hgb_schedule", "hgb_inbound"))
            y = test["delayed_15"].to_numpy(dtype=int)
            per_day.append(
                {
                    "day": str(pd.Timestamp(days[index]).date()),
                    "n": int(len(test)),
                    "roc_auc_hgb_schedule": _safe_auc(y, scores["hgb_schedule"]),
                    "roc_auc_hgb_inbound": _safe_auc(y, scores["hgb_inbound"]),
                    "latency_ms": (time.perf_counter() - started) * 1000.0,
                }
            )
        except Exception as exc:
            failures += 1
            per_day.append({"day": str(pd.Timestamp(days[index]).date()), "error": type(exc).__name__})
    auc_in = [row["roc_auc_hgb_inbound"] for row in per_day if row.get("roc_auc_hgb_inbound") is not None]
    auc_sc = [row["roc_auc_hgb_schedule"] for row in per_day if row.get("roc_auc_hgb_schedule") is not None]
    latency = [row["latency_ms"] for row in per_day if "latency_ms" in row]
    return {
        "replay_days": len(latency),
        "fit_failures": failures,
        "max_iter": max_iter,
        "mean_roc_auc_hgb_schedule": float(np.mean(auc_sc)) if auc_sc else None,
        "mean_roc_auc_hgb_inbound": float(np.mean(auc_in)) if auc_in else None,
        "mean_latency_ms": float(np.mean(latency)) if latency else None,
        "per_day": per_day,
    }


def prepare_month(df: pd.DataFrame) -> pd.DataFrame:
    return attach_turn_features(df)


def run_study(
    jan: pd.DataFrame,
    july: pd.DataFrame,
    *,
    n_boot: int = 400,
    min_flights: int = MIN_FLIGHTS,
    loco_carriers: int = 6,
    min_carrier_rows: int = 5000,
    replay_days: int = 7,
    replay_min_test: int = 100,
    max_iter: int = 60,
    seed: int = 42,
    source: dict | None = None,
) -> dict[str, Any]:
    jan = prepare_month(jan)
    july = prepare_month(july)
    train, test, train_days, test_days = _day_lists(jan)
    print(f"temporal split train={len(train)} test={len(test)}", flush=True)
    temporal = evaluate_split(
        train,
        test,
        max_iter=max_iter,
        n_boot=n_boot,
        min_flights=min_flights,
        seed=seed,
        train_days=train_days,
        test_days=test_days,
    )
    print("external July", flush=True)
    external = evaluate_split(
        jan,
        july,
        max_iter=max_iter,
        n_boot=n_boot,
        min_flights=min_flights,
        seed=seed + 1,
        train_days=_date_strings(jan),
        test_days=_date_strings(july),
    )
    # The external call above passes every January day, including days that were also
    # the temporal test. That is intended: July is trained on the full January month.
    print("leave-one-carrier-out", flush=True)
    loco = leave_one_carrier_out(jan, max_iter=max_iter, n_carriers=loco_carriers, min_rows=min_carrier_rows)
    print("daily replay", flush=True)
    replay = daily_replay(jan, max_iter=max_iter, replay_days=replay_days, min_test=replay_min_test)
    return {
        "dataset": {
            "name": "US DOT BTS Reporting Carrier On-Time Performance",
            "canonical_url": "https://www.transtats.bts.gov/",
            "licence": "US government public domain",
            "label": "delayed_15 is 1 when DepDelay is at least 15 minutes on operated flights",
            "decision_time": (
                "Observed inbound delay is the previous operated leg's arrival delay only when "
                "that aircraft has arrived at this origin at or before scheduled departure. "
                "Scheduled turn slack is known from the operated rotation's scheduled times and "
                "does not use same-flight actual departure time."
            ),
            "link_rule": {
                "min_scheduled_turn_min": 20,
                "max_scheduled_turn_min": 720,
                "same_tail": True,
                "previous_destination_equals_origin": True,
            },
            "event": {
                "airport_day_min_flights": min_flights,
                "elevated_delay_rate": EVENT_RATE,
            },
            "months": {"2023-01": population_summary(jan), "2023-07": population_summary(july)},
            "access": source or {},
        },
        "mechanism": {"2023-01": mechanism_report(jan), "2023-07": mechanism_report(july)},
        "model": {
            "hgb": "HistGradientBoostingClassifier",
            "max_iter": max_iter,
            "random_state": 42,
            "schedule_features": SCHEDULE_FEATURES,
            "inbound_features": INBOUND_FEATURES,
            "baselines": [
                "origin-hour historical delay rate",
                "L2 logistic regression on schedule features",
                "histogram gradient boosting on schedule features",
            ],
        },
        "temporal_holdout_january": temporal,
        "external_july": external,
        "leave_one_carrier_out": loco,
        "operational_daily_replay": replay,
        "maturity": "maturity level 5",
        "limits": [
            "Not a live airline or airport operations-control deployment.",
            "Tail numbers are the operated aircraft in the BTS release, not a night-before plan.",
            "July links do not see June rotations.",
            "Cancelled and diverted flights are excluded, so delays that become cancellations are out of scope.",
            "Inbound delay is a predictive feature. Shared weather can affect both legs, so the comparison is not a causal estimate.",
            "Flight-level accuracy at a 0.5 cutoff is close to the majority class and is not the decision metric.",
        ],
    }
