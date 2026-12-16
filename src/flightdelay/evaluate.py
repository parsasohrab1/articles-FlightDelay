"""Temporal holdout within January, external July, leave-one-carrier-out."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from flightdelay.ingest import FEATURES, featurize
from flightdelay.model import build_model


def _xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = df[FEATURES].to_numpy(dtype=float)
    y = df["delayed_15"].to_numpy(dtype=int)
    return X, y


def temporal_jan_eval(jan: pd.DataFrame, train_frac_days: float = 0.7) -> dict:
    days = np.array(sorted(jan["FlightDate"].dt.normalize().unique()))
    cut = int(len(days) * train_frac_days)
    train_days = set(days[:cut])
    test_days = set(days[cut:])
    train = jan[jan["FlightDate"].dt.normalize().isin(train_days)]
    test = jan[jan["FlightDate"].dt.normalize().isin(test_days)]
    carriers = sorted(jan["Reporting_Airline"].unique())
    origins = sorted(jan["Origin"].unique())
    train_f = featurize(train, carriers, origins)
    test_f = featurize(test, carriers, origins)
    model = build_model()
    X_tr, y_tr = _xy(train_f)
    X_te, y_te = _xy(test_f)
    model.feature_names = FEATURES
    model.fit(X_tr, y_tr)
    metrics = model.evaluate(X_te, y_te)
    return {
        "train_rows": int(len(train_f)),
        "test_rows": int(len(test_f)),
        "split": "jan_early_days_vs_late_days",
        **metrics,
    }


def external_july_eval(jan: pd.DataFrame, july: pd.DataFrame) -> dict:
    carriers = sorted(set(jan["Reporting_Airline"]) | set(july["Reporting_Airline"]))
    origins = sorted(set(jan["Origin"]) | set(july["Origin"]))
    train_f = featurize(jan, carriers, origins)
    test_f = featurize(july, carriers, origins)
    model = build_model()
    X_tr, y_tr = _xy(train_f)
    X_te, y_te = _xy(test_f)
    model.fit(X_tr, y_tr)
    metrics = model.evaluate(X_te, y_te)
    return {"train_month": "2023-01", "test_month": "2023-07", "test_rows": int(len(test_f)), **metrics}


def carrier_day_baseline_eval(jan: pd.DataFrame, train_frac_days: float = 0.7) -> dict:
    """Historical carrier×origin same-weekday delay rate, same temporal split as temporal_jan_eval."""
    days = np.array(sorted(jan["FlightDate"].dt.normalize().unique()))
    cut = int(len(days) * train_frac_days)
    train_days = set(days[:cut])
    test_days = set(days[cut:])
    train = jan[jan["FlightDate"].dt.normalize().isin(train_days)]
    test = jan[jan["FlightDate"].dt.normalize().isin(test_days)]
    rates = (
        train.groupby(["Reporting_Airline", "Origin", "DayOfWeek"])["delayed_15"]
        .mean()
        .rename("p")
        .reset_index()
    )
    test_f = test.merge(rates, on=["Reporting_Airline", "Origin", "DayOfWeek"], how="left")
    global_p = float(train["delayed_15"].mean())
    test_f["p"] = test_f["p"].fillna(global_p)
    y = test_f["delayed_15"].to_numpy(int)
    proba = test_f["p"].to_numpy(float)
    pred = (proba >= 0.5).astype(int)
    acc = float(np.mean(pred == y))
    try:
        auc = float(roc_auc_score(y, proba))
    except ValueError:
        auc = float("nan")
    return {
        "name": "carrier_origin_weekday_historical_rate",
        "split": "jan_early_days_vs_late_days",
        "test_rows": int(len(test_f)),
        "accuracy": acc,
        "roc_auc": auc,
        "positive_rate": float(np.mean(y)),
    }


def leave_one_carrier_out(jan: pd.DataFrame, min_rows: int = 5000) -> dict:
    carriers = jan["Reporting_Airline"].value_counts()
    eligible = carriers[carriers >= min_rows].index.tolist()[:12]
    vocab_c = sorted(jan["Reporting_Airline"].unique())
    vocab_o = sorted(jan["Origin"].unique())
    rows = []
    for held in eligible:
        train = jan[jan["Reporting_Airline"] != held]
        test = jan[jan["Reporting_Airline"] == held]
        train_f = featurize(train, vocab_c, vocab_o)
        test_f = featurize(test, vocab_c, vocab_o)
        model = build_model(max_iter=60)
        X_tr, y_tr = _xy(train_f)
        X_te, y_te = _xy(test_f)
        model.fit(X_tr, y_tr)
        m = model.evaluate(X_te, y_te)
        rows.append({"held_carrier": held, **m})
    return {
        "n_carriers": len(rows),
        "mean_roc_auc": float(np.mean([r["roc_auc"] for r in rows])),
        "per_carrier": rows,
    }