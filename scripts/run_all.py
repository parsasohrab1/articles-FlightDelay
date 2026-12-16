#!/usr/bin/env python3
"""Download public BTS months, score airport-day alerts, write results and figures."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flightdelay.ingest import load_bts_table  # noqa: E402
from flightdelay.plots import plot_results  # noqa: E402
from flightdelay.study import run_study  # noqa: E402


def _convert(value):
    if isinstance(value, dict):
        return {str(key): _convert(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_convert(item) for item in value]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if hasattr(value, "item") and callable(value.item):
        try:
            return _convert(value.item())
        except (ValueError, AttributeError):
            pass
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _month_file(data_dir: Path, key: str) -> Path:
    for name in (f"bts_{key}.zip", f"bts_{key}.csv.gz", f"bts_{key}.csv"):
        path = data_dir / name
        if path.exists() and path.stat().st_size > 1000:
            return path
    raise FileNotFoundError(f"missing BTS month {key} in {data_dir}")


def main() -> None:
    subprocess.run([sys.executable, str(ROOT / "scripts" / "download_data.py")], check=True)
    data_dir = ROOT / "data"
    source = json.loads((data_dir / "SOURCE.json").read_text(encoding="utf-8"))
    january_path = _month_file(data_dir, "2023_01")
    july_path = _month_file(data_dir, "2023_07")
    source["sha256"] = {january_path.name: _sha256(january_path), july_path.name: _sha256(july_path)}
    january = load_bts_table(january_path)
    july = load_bts_table(july_path)
    results = run_study(january, july, source=source)
    payload = _convert(results)
    out_dir = ROOT / "results"
    fig_dir = ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for stale in fig_dir.glob("*"):
        if stale.is_file():
            stale.unlink()
    plot_results(results_path, fig_dir)
    summary = {
        "january_rows": payload["dataset"]["months"]["2023-01"]["rows"],
        "july_rows": payload["dataset"]["months"]["2023-07"]["rows"],
        "temporal_roc_auc": {
            name: payload["temporal_holdout_january"]["flight"][name]["roc_auc"]
            for name in ("origin_hour_rate", "logistic_schedule", "hgb_schedule", "hgb_inbound")
        },
        "july_roc_auc": {
            name: payload["external_july"]["flight"][name]["roc_auc"]
            for name in ("origin_hour_rate", "logistic_schedule", "hgb_schedule", "hgb_inbound")
        },
        "temporal_airport_ap": {
            name: payload["temporal_holdout_january"]["airport_day"][name]["average_precision_event_0_25"]
            for name in ("origin_hour_rate", "hgb_schedule", "hgb_inbound")
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
