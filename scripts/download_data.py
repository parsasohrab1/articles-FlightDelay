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
# Observed complete downloads on this runner (bytes).
MIN_BYTES = {
    "bts_2023_01.zip": 20_000_000,
    "bts_2023_07.zip": 20_000_000,
    "bts_2023_01.csv.gz": 5_000_000,
    "bts_2023_07.csv.gz": 5_000_000,
}


def usable(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    need = MIN_BYTES.get(path.name)
    if need is not None and path.stat().st_size < need:
        return False
    if path.suffix == ".zip":
        import zipfile

        try:
            with zipfile.ZipFile(path) as zf:
                zf.testzip()
                if not any(n.lower().endswith(".csv") for n in zf.namelist()):
                    return False
        except (OSError, zipfile.BadZipFile):
            return False
    if path.name.endswith(".csv.gz"):
        import gzip

        try:
            with gzip.open(path, "rb") as f:
                f.read(4096)
        except OSError:
            return False
    return True


def remove_bad(path: Path) -> None:
    if path.exists() and not usable(path):
        path.unlink(missing_ok=True)


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if usable(dest):
        print(f"skip (valid): {dest}")
        return
    remove_bad(dest)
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
    if usable(dst_zip):
        return "bts_prezip"
    if usable(dst_gz):
        return "huggingface_mirror"
    remove_bad(dst_zip)
    remove_bad(dst_gz)
    try:
        fetch(bts_url, shard_zip)
        if usable(shard_zip):
            shutil.copy2(shard_zip, dst_zip)
            return "bts_prezip"
        remove_bad(shard_zip)
    except (requests.RequestException, OSError) as exc:
        print(f"BTS PREZIP failed ({exc}); trying Hugging Face mirror")
    fetch(HF[gz_name], shard / gz_name)
    if usable(shard / gz_name):
        shutil.copy2(shard / gz_name, dst_gz)
        return "huggingface_mirror"
    remove_bad(shard / gz_name)
    raise RuntimeError(f"Could not download a valid month file for {gz_name}")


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


def resolve_month_path(data_dir: Path, stem: str) -> Path:
    """Prefer a valid zip, else valid gzip; raises FileNotFoundError if neither."""
    zip_p = data_dir / f"{stem}.zip"
    gz_p = data_dir / f"{stem}.csv.gz"
    if usable(zip_p):
        return zip_p
    if usable(gz_p):
        return gz_p
    raise FileNotFoundError(f"No valid BTS month in {data_dir} for {stem}")


if __name__ == "__main__":
    main()