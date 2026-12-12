from pathlib import Path

import pytest

from flightdelay.ingest import load_bts_zip

DATA = Path(__file__).resolve().parents[1] / "data"


def test_bts_jan_loads():
    z = DATA / "bts_2023_01.zip"
    if not z.exists():
        pytest.skip("missing data")
    df = load_bts_zip(z, chunksize=100_000)
    assert len(df) > 400_000
    assert df["delayed_15"].mean() > 0.05