#!/usr/bin/env python3
"""Fetch January and July 2023 BTS reporting-carrier on-time tables.

The canonical files are the TranStats PREZIP months. If that host returns
an empty reply, the script uses the public column subset at
huggingface.co/datasets/NunoBatista/bts-ontime-2022-2023, which is an
unchanged extract of those PREZIP files (US government public domain).
"""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import requests

OFFICIAL = {
    "2023_01": (
        "https://transtats.bts.gov/PREZIP/"
        "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2023_1.zip"
    ),
    "2023_07": (
        "https://transtats.bts.gov/PREZIP/"
        "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2023_7.zip"
    ),
}
MIRROR = {
    "2023_01": (
        "https://huggingface.co/datasets/NunoBatista/bts-ontime-2022-2023/"
        "resolve/main/data/bts_2023_01.csv.gz"
    ),
    "2023_07": (
        "https://huggingface.co/datasets/NunoBatista/bts-ontime-2022-2023/"
        "resolve/main/data/bts_2023_07.csv.gz"
    ),
}
HEADERS = {"User-Agent": "articles-FlightDelay research download"}


def _download(url: str, dest: Path, timeout: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout, headers=HEADERS) as response:
        response.raise_for_status()
        with open(dest, "wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 20):
                if chunk:
                    handle.write(chunk)
    if dest.stat().st_size < 1000:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"download too small: {url}")


def fetch_month(key: str, data_dir: Path) -> dict:
    zip_path = data_dir / f"bts_{key}.zip"
    gz_path = data_dir / f"bts_{key}.csv.gz"
    if zip_path.exists() and zip_path.stat().st_size > 1000:
        return {"month": key, "path": str(zip_path), "source": "official_prezip_cached", "url": OFFICIAL[key]}
    if gz_path.exists() and gz_path.stat().st_size > 1000:
        return {"month": key, "path": str(gz_path), "source": "public_extract_cached", "url": MIRROR[key]}
    try:
        print(f"download official {OFFICIAL[key]}")
        _download(OFFICIAL[key], zip_path, timeout=120)
        return {"month": key, "path": str(zip_path), "source": "official_prezip", "url": OFFICIAL[key]}
    except Exception as exc:
        print(f"official download failed ({type(exc).__name__}: {exc}); using public extract")
        zip_path.unlink(missing_ok=True)
        _download(MIRROR[key], gz_path, timeout=300)
        return {
            "month": key,
            "path": str(gz_path),
            "source": "public_extract_of_prezip",
            "url": MIRROR[key],
            "official_url": OFFICIAL[key],
            "official_error": f"{type(exc).__name__}: {exc}",
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    records = [fetch_month(key, args.data_dir) for key in ("2023_01", "2023_07")]
    payload = {
        "canonical_dataset": "US DOT BTS Reporting Carrier On-Time Performance",
        "canonical_url": "https://www.transtats.bts.gov/",
        "licence": "US government public domain",
        "mirror_note": (
            "huggingface.co/datasets/NunoBatista/bts-ontime-2022-2023 is a public "
            "column subset of the TranStats PREZIP months. Rows are the BTS rows."
        ),
        "months": records,
    }
    (args.data_dir / "SOURCE.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
