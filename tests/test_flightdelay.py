from pathlib import Path

import pytest

from flightdelay.ingest import load_bts_month

DATA = Path(__file__).resolve().parents[1] / "data"


def _jan_path() -> Path | None:
    for name in ("bts_2023_01.zip", "bts_2023_01.csv.gz"):
        p = DATA / name
        if p.exists():
            return p
    return None


def test_bts_jan_loads():
    z = _jan_path()
    if z is None:
        pytest.skip("missing data")
    df = load_bts_month(z, chunksize=100_000)
    assert len(df) > 400_000
    assert df["delayed_15"].mean() > 0.05