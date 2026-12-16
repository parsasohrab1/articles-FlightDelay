"""Load BTS OTP CSV inside PREZIP archives or HuggingFace gzip mirrors."""
from __future__ import annotations

import gzip
import zipfile
from pathlib import Path

import pandas as pd

USECOLS = [
    "Year",
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "FlightDate",
    "Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "DepDelay",
    "ArrDelay",
    "Cancelled",
    "Diverted",
    "Distance",
]


HF_COLMAP = {
    "FL_DATE": "FlightDate",
    "OP_UNIQUE_CARRIER": "Reporting_Airline",
    "ORIGIN": "Origin",
    "DEST": "Dest",
    "CRS_DEP_TIME": "CRSDepTime",
    "DEP_DELAY": "DepDelay",
    "ARR_DELAY": "ArrDelay",
    "CANCELLED": "Cancelled",
    "DIVERTED": "Diverted",
    "DISTANCE": "Distance",
}


def _finalize_bts(df: pd.DataFrame) -> pd.DataFrame:
    if "Year" not in df.columns:
        df["FlightDate"] = pd.to_datetime(df["FlightDate"], errors="coerce")
        df["Year"] = df["FlightDate"].dt.year
        df["Month"] = df["FlightDate"].dt.month
        df["DayofMonth"] = df["FlightDate"].dt.day
        df["DayOfWeek"] = df["FlightDate"].dt.dayofweek + 1
    df["FlightDate"] = pd.to_datetime(df["FlightDate"], errors="coerce")
    df = df.dropna(subset=["FlightDate", "DepDelay", "Origin", "Dest", "Reporting_Airline"])
    df["DepDelay"] = pd.to_numeric(df["DepDelay"], errors="coerce")
    df["ArrDelay"] = pd.to_numeric(df["ArrDelay"], errors="coerce")
    df["Distance"] = pd.to_numeric(df["Distance"], errors="coerce").fillna(0)
    df["CRSDepTime"] = pd.to_numeric(df["CRSDepTime"], errors="coerce").fillna(0)
    df["Cancelled"] = pd.to_numeric(df["Cancelled"], errors="coerce").fillna(0)
    df["Diverted"] = pd.to_numeric(df["Diverted"], errors="coerce").fillna(0)
    df["delayed_15"] = (df["DepDelay"] > 15).astype(int)
    df["dep_hour"] = (df["CRSDepTime"] // 100).clip(0, 23)
    return df


def load_bts_gz(path: Path, chunksize: int = 250_000) -> pd.DataFrame:
    hf_use = list(HF_COLMAP.keys())
    parts = []
    with gzip.open(path, "rt") as f:
        for chunk in pd.read_csv(f, usecols=hf_use, chunksize=chunksize, low_memory=False):
            chunk = chunk.rename(columns=HF_COLMAP)
            chunk = chunk[(chunk["Cancelled"] == 0) & (chunk["Diverted"] == 0)]
            parts.append(chunk)
    return _finalize_bts(pd.concat(parts, ignore_index=True))


def load_bts_month(path: Path, chunksize: int = 250_000) -> pd.DataFrame:
    if path.suffix == ".gz":
        return load_bts_gz(path, chunksize=chunksize)
    return load_bts_zip(path, chunksize=chunksize)


def load_bts_zip(path: Path, chunksize: int = 250_000) -> pd.DataFrame:
    with zipfile.ZipFile(path) as zf:
        csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        parts = []
        for chunk in pd.read_csv(zf.open(csv_name), usecols=USECOLS, chunksize=chunksize, low_memory=False):
            chunk = chunk[(chunk["Cancelled"] == 0) & (chunk["Diverted"] == 0)]
            parts.append(chunk)
    return _finalize_bts(pd.concat(parts, ignore_index=True))


def featurize(df: pd.DataFrame, carriers: list[str], origins: list[str]) -> pd.DataFrame:
    out = df.copy()
    dests = sorted(df["Dest"].unique())
    out["carrier_idx"] = (
        out["Reporting_Airline"].astype("category").cat.set_categories(carriers).cat.codes
    )
    out["origin_idx"] = out["Origin"].astype("category").cat.set_categories(origins).cat.codes
    out["dest_idx"] = out["Dest"].astype("category").cat.set_categories(dests).cat.codes
    return out


FEATURES = ["DayOfWeek", "dep_hour", "Distance", "carrier_idx", "origin_idx", "dest_idx"]