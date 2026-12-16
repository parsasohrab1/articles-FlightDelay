"""Load public BTS reporting-carrier on-time tables and build turn features.

Inbound arrival delay is taken from the previous operated leg of the same
tail only when that leg's destination is this origin, the scheduled gap is
between 20 and 720 minutes, and the inbound aircraft has already arrived
at or before this flight's scheduled departure. Scheduled turn slack uses
the same link but does not require the inbound to have arrived.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

MIN_SCHEDULED_TURN_MIN = 20
MAX_SCHEDULED_TURN_MIN = 720

COLUMN_MAP = {
    "FL_DATE": "FlightDate",
    "OP_UNIQUE_CARRIER": "Reporting_Airline",
    "TAIL_NUM": "Tail_Number",
    "ORIGIN": "Origin",
    "DEST": "Dest",
    "CRS_DEP_TIME": "CRSDepTime",
    "CRS_ARR_TIME": "CRSArrTime",
    "CRS_ELAPSED_TIME": "CRSElapsedTime",
    "DISTANCE": "Distance",
    "ARR_DELAY": "ArrDelay",
    "DEP_DELAY": "DepDelay",
    "CANCELLED": "Cancelled",
    "DIVERTED": "Diverted",
    "DAY_OF_WEEK": "DayOfWeek",
}

REQUIRED = [
    "FlightDate",
    "Reporting_Airline",
    "Tail_Number",
    "Origin",
    "Dest",
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
    "ArrDelay",
    "DepDelay",
    "Cancelled",
    "Diverted",
]


def hhmm_to_minutes(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    hours = np.floor(values / 100.0)
    minutes = values - hours * 100.0
    total = hours * 60.0 + minutes
    return pd.Series(np.where(values.isna(), np.nan, total), index=series.index)


def _read_frame(path: Path) -> pd.DataFrame:
    name = path.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(path) as archive:
            csv_name = next(item for item in archive.namelist() if item.lower().endswith(".csv"))
            frame = pd.read_csv(archive.open(csv_name), low_memory=False)
    elif name.endswith(".csv.gz") or name.endswith(".gz"):
        frame = pd.read_csv(path, compression="gzip", low_memory=False)
    elif name.endswith(".csv"):
        frame = pd.read_csv(path, low_memory=False)
    else:
        raise ValueError(f"unsupported BTS file: {path}")
    return frame.rename(columns={key: value for key, value in COLUMN_MAP.items() if key in frame.columns})


def _clean(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED if column not in frame.columns]
    if missing:
        raise ValueError(f"BTS table is missing columns: {missing}")
    out = frame.copy()
    out["FlightDate"] = pd.to_datetime(out["FlightDate"], errors="coerce")
    for column in ("DepDelay", "ArrDelay", "Distance", "CRSElapsedTime", "Cancelled", "Diverted", "CRSDepTime"):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    operated = out["Cancelled"].fillna(1).eq(0) & out["Diverted"].fillna(1).eq(0)
    out = out.loc[operated].copy()
    out = out.dropna(subset=["FlightDate", "DepDelay", "Origin", "Dest", "Reporting_Airline", "CRSDepTime"])
    out["Origin"] = out["Origin"].astype(str).str.strip()
    out["Dest"] = out["Dest"].astype(str).str.strip()
    out["Reporting_Airline"] = out["Reporting_Airline"].astype(str).str.strip()
    out["Tail_Number"] = out["Tail_Number"].astype(str).str.strip()
    out["delayed_15"] = (out["DepDelay"] >= 15).astype(int)
    hour = np.floor(out["CRSDepTime"] / 100.0)
    hour = np.where(hour >= 24, 0, hour)
    out["dep_hour"] = pd.Series(hour, index=out.index).clip(0, 23).astype(int)
    if "DayOfWeek" not in out.columns or out["DayOfWeek"].isna().all():
        out["DayOfWeek"] = out["FlightDate"].dt.day_of_week + 1
    else:
        out["DayOfWeek"] = pd.to_numeric(out["DayOfWeek"], errors="coerce").fillna(out["FlightDate"].dt.day_of_week + 1).astype(int)
    out["Distance"] = out["Distance"].fillna(out["Distance"].median())
    keep = [
        "FlightDate",
        "DayOfWeek",
        "Reporting_Airline",
        "Tail_Number",
        "Origin",
        "Dest",
        "CRSDepTime",
        "CRSArrTime",
        "CRSElapsedTime",
        "Distance",
        "DepDelay",
        "ArrDelay",
        "dep_hour",
        "delayed_15",
    ]
    return out[keep].reset_index(drop=True)


def load_bts_table(path: Path) -> pd.DataFrame:
    return _clean(_read_frame(Path(path)))


def load_bts_zip(path: Path, chunksize: int = 250_000) -> pd.DataFrame:
    """Backward-compatible loader. ``chunksize`` is accepted and unused."""
    del chunksize
    return load_bts_table(path)


def attach_turn_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dep_min = hhmm_to_minutes(out["CRSDepTime"])
    arr_min = hhmm_to_minutes(out["CRSArrTime"])
    elapsed = pd.to_numeric(out["CRSElapsedTime"], errors="coerce")
    clock = arr_min - dep_min
    clock = np.where(clock < -30, clock + 1440, clock)
    clock = np.where(clock < 0, np.nan, clock)
    use_elapsed = elapsed.notna() & (elapsed > 0) & (elapsed <= 20 * 60)
    block = np.where(use_elapsed, elapsed.to_numpy(), clock)
    out["sched_dep"] = out["FlightDate"].dt.normalize() + pd.to_timedelta(dep_min.fillna(0), unit="m")
    out.loc[dep_min.isna(), "sched_dep"] = pd.NaT
    out["sched_arr"] = out["sched_dep"] + pd.to_timedelta(block, unit="m")
    out.loc[pd.isna(block), "sched_arr"] = pd.NaT
    out["actual_arr"] = out["sched_arr"] + pd.to_timedelta(out["ArrDelay"], unit="m")
    out.loc[out["ArrDelay"].isna() | out["sched_arr"].isna(), "actual_arr"] = pd.NaT

    tail = out["Tail_Number"].astype("string").str.strip()
    bad = tail.isna() | tail.eq("") | tail.str.lower().isin(["nan", "none", "null", "<na>"])
    out["_tail"] = tail.mask(bad)
    out = out.sort_values(["_tail", "sched_dep"], kind="mergesort", na_position="last")
    grouped = out.groupby("_tail", dropna=True, sort=False)
    prev_dest = grouped["Dest"].shift(1)
    prev_sched_arr = grouped["sched_arr"].shift(1)
    prev_actual_arr = grouped["actual_arr"].shift(1)
    prev_arr_delay = grouped["ArrDelay"].shift(1)
    gap = (out["sched_dep"] - prev_sched_arr).dt.total_seconds() / 60.0
    linked = out["_tail"].notna() & prev_dest.notna() & prev_dest.eq(out["Origin"]) & gap.between(
        MIN_SCHEDULED_TURN_MIN, MAX_SCHEDULED_TURN_MIN
    )
    observed = linked & prev_actual_arr.notna() & (prev_actual_arr <= out["sched_dep"])
    out["scheduled_turn_slack_min"] = np.where(linked, gap, np.nan)
    out["inbound_arr_delay_min"] = np.where(observed, prev_arr_delay, np.nan)
    return out.drop(columns=["_tail", "sched_dep", "sched_arr", "actual_arr"]).reset_index(drop=True)


def fit_category_maps(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    maps = {}
    for column, key in (
        ("Reporting_Airline", "carrier"),
        ("Origin", "origin"),
        ("Dest", "dest"),
    ):
        values = sorted(df[column].dropna().astype(str).unique())
        maps[key] = {value: index for index, value in enumerate(values)}
    return maps


def apply_category_maps(df: pd.DataFrame, maps: dict[str, dict[str, int]]) -> pd.DataFrame:
    out = df.copy()
    out["carrier_idx"] = out["Reporting_Airline"].astype(str).map(maps["carrier"]).fillna(-1).astype(int)
    out["origin_idx"] = out["Origin"].astype(str).map(maps["origin"]).fillna(-1).astype(int)
    out["dest_idx"] = out["Dest"].astype(str).map(maps["dest"]).fillna(-1).astype(int)
    return out
