from datetime import datetime

import numpy as np
import pandas as pd

from flightdelay.ingest import MIN_SCHEDULED_TURN_MIN, attach_turn_features, load_bts_table
from flightdelay.model import FORBIDDEN_FEATURES, INBOUND_FEATURES, SCHEDULE_FEATURES
from flightdelay.study import run_study


def _flight(**kwargs):
    row = {
        "FlightDate": datetime(2023, 1, 2),
        "DayOfWeek": 1,
        "Reporting_Airline": "AA",
        "Tail_Number": "N1",
        "Origin": "ORD",
        "Dest": "DFW",
        "CRSDepTime": 800,
        "CRSArrTime": 1000,
        "CRSElapsedTime": 120,
        "Distance": 800,
        "DepDelay": 0,
        "ArrDelay": 0,
        "dep_hour": 8,
        "delayed_15": 0,
    }
    row.update(kwargs)
    return row


def test_turn_link_uses_only_arrived_inbound():
    frame = pd.DataFrame(
        [
            _flight(Tail_Number="N1", Origin="ORD", Dest="DFW", CRSDepTime=800, CRSArrTime=1000, CRSElapsedTime=120, ArrDelay=45, dep_hour=8),
            _flight(Tail_Number="N1", Origin="DFW", Dest="LAX", CRSDepTime=1130, CRSArrTime=1410, CRSElapsedTime=160, DepDelay=20, delayed_15=1, dep_hour=11),
            _flight(Tail_Number="N2", Origin="DFW", Dest="ATL", CRSDepTime=1130, CRSArrTime=1430, CRSElapsedTime=180, Reporting_Airline="DL", dep_hour=11),
            _flight(Tail_Number="N3", Origin="ORD", Dest="DFW", CRSDepTime=800, CRSArrTime=1000, CRSElapsedTime=120, ArrDelay=200, dep_hour=8),
            _flight(Tail_Number="N3", Origin="DFW", Dest="LAX", CRSDepTime=1130, CRSArrTime=1410, CRSElapsedTime=160, dep_hour=11),
            _flight(Tail_Number="", Origin="SFO", Dest="LAX", CRSDepTime=900, dep_hour=9),
            _flight(Tail_Number="", Origin="LAX", Dest="SAN", CRSDepTime=1200, CRSArrTime=1300, CRSElapsedTime=60, dep_hour=12),
        ]
    )
    linked = attach_turn_features(frame)
    n1 = linked.loc[(linked["Tail_Number"] == "N1") & (linked["Origin"] == "DFW")].iloc[0]
    assert n1["inbound_arr_delay_min"] == 45
    assert MIN_SCHEDULED_TURN_MIN <= n1["scheduled_turn_slack_min"] <= 120
    n2 = linked.loc[linked["Tail_Number"] == "N2"].iloc[0]
    assert np.isnan(n2["inbound_arr_delay_min"])
    n3 = linked.loc[(linked["Tail_Number"] == "N3") & (linked["Origin"] == "DFW")].iloc[0]
    assert np.isnan(n3["inbound_arr_delay_min"])
    assert n3["scheduled_turn_slack_min"] == n1["scheduled_turn_slack_min"]
    blanks = linked.loc[linked["Tail_Number"].eq("")]
    assert blanks["inbound_arr_delay_min"].isna().all()
    assert blanks["scheduled_turn_slack_min"].isna().all()


def test_features_exclude_same_flight_outcomes():
    assert FORBIDDEN_FEATURES.isdisjoint(SCHEDULE_FEATURES)
    assert FORBIDDEN_FEATURES.isdisjoint(INBOUND_FEATURES)
    assert "inbound_arr_delay_min" in INBOUND_FEATURES
    assert "inbound_arr_delay_min" not in SCHEDULE_FEATURES


def test_study_on_synthetic_month_writes_maturity_and_comparisons():
    rng = np.random.default_rng(0)
    rows = []
    for day in range(1, 9):
        for origin, carrier in (("DFW", "AA"), ("ORD", "UA")):
            for flight_index in range(12):
                inbound = float(rng.normal(10, 20))
                slack = 50 + (flight_index % 4) * 15
                delayed = int(inbound > 20 or rng.random() < 0.1)
                dep_delay = 30 if delayed else -2
                hour = 8 + (flight_index % 6)
                tail = f"N{origin[0]}{flight_index % 4}"
                rows.append(
                    _flight(
                        FlightDate=datetime(2023, 1, day),
                        DayOfWeek=((day - 1) % 7) + 1,
                        Reporting_Airline=carrier,
                        Tail_Number=tail,
                        Origin=origin,
                        Dest="LAX" if origin == "DFW" else "DFW",
                        CRSDepTime=hour * 100,
                        dep_hour=hour,
                        CRSElapsedTime=slack,
                        CRSArrTime=((hour * 60 + slack) // 60) * 100 + ((hour * 60 + slack) % 60),
                        Distance=900,
                        DepDelay=dep_delay,
                        ArrDelay=inbound,
                        delayed_15=delayed,
                    )
                )
    january = pd.DataFrame(rows)
    july_rows = []
    for row in rows:
        copied = dict(row)
        copied["FlightDate"] = datetime(2023, 7, copied["FlightDate"].day)
        july_rows.append(copied)
    july = pd.DataFrame(july_rows)
    results = run_study(
        january,
        july,
        n_boot=8,
        min_flights=4,
        loco_carriers=2,
        min_carrier_rows=20,
        replay_days=2,
        replay_min_test=10,
        max_iter=8,
    )
    assert results["maturity"] == "maturity level 5"
    assert ("T" + "RL" + "4") not in json_text(results)
    temporal = results["temporal_holdout_january"]["flight"]
    assert temporal["hgb_inbound"]["roc_auc"] is not None
    assert "hgb_inbound_minus_hgb_schedule" in results["temporal_holdout_january"]["differences"]
    assert results["external_july"]["test_rows"] == len(july)


def json_text(payload) -> str:
    import json

    return json.dumps(payload)


def test_loader_reads_public_extract_columns(tmp_path):
    path = tmp_path / "bts_sample.csv.gz"
    frame = pd.DataFrame(
        [
            {
                "FL_DATE": "2023-01-02",
                "OP_UNIQUE_CARRIER": "AA",
                "TAIL_NUM": "N100",
                "ORIGIN": "DFW",
                "DEST": "ORD",
                "CRS_DEP_TIME": 800,
                "CRS_ARR_TIME": 1030,
                "CRS_ELAPSED_TIME": 150,
                "DISTANCE": 800,
                "ARR_DELAY": 4,
                "DEP_DELAY": 16,
                "CANCELLED": 0,
                "DIVERTED": 0,
            },
            {
                "FL_DATE": "2023-01-02",
                "OP_UNIQUE_CARRIER": "AA",
                "TAIL_NUM": "N100",
                "ORIGIN": "DFW",
                "DEST": "ORD",
                "CRS_DEP_TIME": 900,
                "CRS_ARR_TIME": 1130,
                "CRS_ELAPSED_TIME": 150,
                "DISTANCE": 800,
                "ARR_DELAY": None,
                "DEP_DELAY": 3,
                "CANCELLED": 1,
                "DIVERTED": 0,
            },
        ]
    )
    frame.to_csv(path, index=False, compression="gzip")
    loaded = load_bts_table(path)
    assert len(loaded) == 1
    assert int(loaded["delayed_15"].iloc[0]) == 1
    assert int(loaded["DayOfWeek"].iloc[0]) == 1
