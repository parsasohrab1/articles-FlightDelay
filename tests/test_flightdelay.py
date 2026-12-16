from pathlib import Path

import pytest

from flightdelay.ingest import load_bts_month

DATA = Path(__file__).resolve().parents[1] / "data"


def _jan_path() -> Path | None:
    import sys

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    from download_data import resolve_month_path  # noqa: E402

    try:
        return resolve_month_path(DATA, "bts_2023_01")
    except FileNotFoundError:
        return None


def test_bts_jan_loads():
    z = _jan_path()
    if z is None:
        pytest.skip("missing data")
    df = load_bts_month(z, chunksize=100_000)
    assert len(df) > 400_000
    assert df["delayed_15"].mean() > 0.05