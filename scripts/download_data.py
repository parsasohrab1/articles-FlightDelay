#!/usr/bin/env python3
"""Fetch BTS On-Time Performance PREZIP months (2023 January and July)."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import requests

BTS = {
    "2023_1": (
        "https://transtats.bts.gov/PREZIP/"
        "On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2023_1.zip"
    ),
    "2023_7": (
        "https://transtats.bts.gov/PREZIP/"
        "On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2023_7.zip"
    ),
}
DEFAULT_SHARD = Path("/tmp/shardB-data")


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"skip (exists): {dest}")
        return
    print(f"download {url}")
    with requests.get(url, stream=True, timeout=900) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=Path, default=DEFAULT_SHARD)
    p.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = p.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "bts_2023_01.zip": ("2023_1", BTS["2023_1"]),
        "bts_2023_07.zip": ("2023_7", BTS["2023_7"]),
    }
    for fname, (_, url) in mapping.items():
        shard_path = args.shard / fname
        fetch(url, shard_path)
        dst = args.data_dir / fname
        if not dst.exists():
            shutil.copy2(shard_path, dst)


if __name__ == "__main__":
    main()