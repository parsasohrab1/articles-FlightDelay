#!/usr/bin/env python3
"""Fetch BTS On-Time Performance months (2023 January and July).

Primary: BTS Transtats PREZIP zips.
Fallback: NunoBatista/bts-ontime-2022-2023 on Hugging Face (same public BTS rows, gzipped CSV).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import requests

BTS = {
    "2023_1": (
        "https://transtats.bts.gov/PREZIP/"
        "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2023_1.zip"
    ),
    "2023_7": (
        "https://transtats.bts.gov/PREZIP/"
        "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2023_7.zip"
    ),
}
HF_BASE = "https://huggingface.co/datasets/NunoBatista/bts-ontime-2022-2023/resolve/main/data"
HF = {
    "bts_2023_01.csv.gz": f"{HF_BASE}/bts_2023_01.csv.gz",
    "bts_2023_07.csv.gz": f"{HF_BASE}/bts_2023_07.csv.gz",
}
DEFAULT_SHARD = Path("/tmp/shardB-data")


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"skip (exists): {dest}")
        return
    print(f"download {url}")
    with requests.get(url, stream=True, timeout=900, headers={"User-Agent": "articles-FlightDelay/1.0"}) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)


def ensure_month(shard: Path, data_dir: Path, zip_name: str, bts_url: str, gz_name: str) -> str:
    """Return provenance tag: bts_prezip or huggingface_mirror."""
    shard_zip = shard / zip_name
    dst_zip = data_dir / zip_name
    dst_gz = data_dir / gz_name
    if dst_zip.exists() and dst_zip.stat().st_size > 0:
        return "bts_prezip"
    if dst_gz.exists() and dst_gz.stat().st_size > 0:
        return "huggingface_mirror"
    try:
        fetch(bts_url, shard_zip)
        if not dst_zip.exists():
            shutil.copy2(shard_zip, dst_zip)
        return "bts_prezip"
    except (requests.RequestException, OSError) as exc:
        print(f"BTS PREZIP failed ({exc}); trying Hugging Face mirror")
    fetch(HF[gz_name], shard / gz_name)
    if not dst_gz.exists():
        shutil.copy2(shard / gz_name, dst_gz)
    return "huggingface_mirror"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=Path, default=DEFAULT_SHARD)
    p.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = p.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    prov = {}
    prov["jan_2023"] = ensure_month(
        args.shard, args.data_dir, "bts_2023_01.zip", BTS["2023_1"], "bts_2023_01.csv.gz"
    )
    prov["jul_2023"] = ensure_month(
        args.shard, args.data_dir, "bts_2023_07.zip", BTS["2023_7"], "bts_2023_07.csv.gz"
    )
    meta = args.data_dir / "download_provenance.json"
    import json

    meta.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(json.dumps(prov))


if __name__ == "__main__":
    main()