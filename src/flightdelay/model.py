"""Schedule-only and inbound-delay departure models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

SCHEDULE_FEATURES = [
    "DayOfWeek",
    "dep_hour",
    "Distance",
    "scheduled_turn_slack_min",
    "carrier_idx",
    "origin_idx",
    "dest_idx",
]
INBOUND_FEATURES = SCHEDULE_FEATURES + ["inbound_arr_delay_min"]
# Same-flight outcomes are not features. Inbound delay is the previous leg only.
FORBIDDEN_FEATURES = {
    "DepDelay",
    "ArrDelay",
    "DepTime",
    "ArrTime",
    "DepDelayMinutes",
    "ArrDelayMinutes",
    "TaxiOut",
    "ActualElapsedTime",
}


def _xy(df: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    overlap = FORBIDDEN_FEATURES.intersection(features)
    if overlap:
        raise ValueError(f"refusing outcome columns as features: {sorted(overlap)}")
    return df[features].to_numpy(dtype=float), df["delayed_15"].to_numpy(dtype=int)


def fit_hgb(train: pd.DataFrame, test: pd.DataFrame, features: list[str], max_iter: int) -> np.ndarray:
    model = HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=0.08,
        max_depth=6,
        min_samples_leaf=40,
        l2_regularization=0.1,
        random_state=42,
    )
    x_train, y_train = _xy(train, features)
    model.fit(x_train, y_train)
    x_test, _ = _xy(test, features)
    return model.predict_proba(x_test)[:, 1]


def fit_origin_hour(train: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    table = (
        train.groupby(["Origin", "dep_hour"], sort=False)["delayed_15"]
        .mean()
        .rename("rate")
        .reset_index()
    )
    return table, float(train["delayed_15"].mean())


def predict_origin_hour(df: pd.DataFrame, table: pd.DataFrame, global_rate: float) -> np.ndarray:
    merged = df[["Origin", "dep_hour"]].merge(table, on=["Origin", "dep_hour"], how="left")
    return merged["rate"].fillna(global_rate).to_numpy(dtype=float)


def fit_logistic(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    numeric = ["DayOfWeek", "dep_hour", "Distance", "scheduled_turn_slack_min"]
    transformer = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            ("carrier", OneHotEncoder(handle_unknown="ignore"), ["Reporting_Airline"]),
        ]
    )
    model = Pipeline(
        [
            ("columns", transformer),
            ("clf", LogisticRegression(max_iter=400, random_state=42)),
        ]
    )
    model.fit(train[numeric + ["Reporting_Airline"]], train["delayed_15"].to_numpy(dtype=int))
    return model.predict_proba(test[numeric + ["Reporting_Airline"]])[:, 1]
