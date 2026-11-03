import csv
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)

HEADER = (Path(__file__).parent / "header.csv").read_text().strip().split(",")

# npi, state, type, brand, generic, claims, fills, days, cost, benes
ROWS = {
    2022: [
        ("1000000001", "OH", "Endocrinology", "Ozempic", "Semaglutide", 100, 120, 3600, "90000.00", 40),
        ("1000000001", "OH", "Endocrinology", "Trulicity", "Dulaglutide", 50, 55, 1650, "45000.00", ""),
        ("1000000001", "OH", "Endocrinology", "Metformin Hcl", "Metformin Hcl", 200, 220, 6600, "2000.00", 80),
        ("1000000002", "TX", "Family Practice", "Victoza 3-Pak", "Liraglutide", 20, 20, 600, "15000.00", 12),
        ("1000000002", "TX", "Family Practice", "Xultophy", "Insulin Degludec/Liraglutide", 15, 15, 450, "9000.00", ""),
        ("1000000002", "TX", "Family Practice", "Lisinopril", "Lisinopril", 300, 330, 9900, "900.00", 150),
        ("12345", "TX", "Family Practice", "Ozempic", "Semaglutide", 30, 30, 900, "27000.00", 11),  # bad NPI
        ("1000000003", "CA", "Nurse Practitioner", "Ozempic", "Semaglutide", 5, 5, 150, "4500.00", ""),  # below CMS floor
    ],
    2023: [
        ("1000000001", "OH", "Endocrinology", "Ozempic", "Semaglutide", 150, 180, 5400, "140000.00", 60),
        ("1000000001", "OH", "Endocrinology", "Mounjaro", "Tirzepatide", 40, 44, 1320, "42000.00", 15),
        ("1000000001", "OH", "Endocrinology", "Mounjaro", "Tirzepatide", 40, 44, 1320, "42000.00", 15),  # duplicate
        ("1000000003", "CA", "Nurse Practitioner", "Rybelsus", "Semaglutide", 25, 25, 750, "22000.00", ""),
        ("1000000003", "CA", "Nurse Practitioner", "Atorvastatin Calcium", "Atorvastatin Calcium", 90, 99, 2970, "500.00", 45),
    ],
}


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    for year, rows in ROWS.items():
        with open(d / f"partd_{year}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(HEADER)
            for npi, st, typ, brand, gen, clm, fills, days, cost, benes in rows:
                r = {"Prscrbr_NPI": npi, "Prscrbr_Last_Org_Name": "Doe", "Prscrbr_First_Name": "Pat",
                     "Prscrbr_City": "Columbus" if st == "OH" else "Austin", "Prscrbr_State_Abrvtn": st,
                     "Prscrbr_State_FIPS": "39", "Prscrbr_Type": typ, "Prscrbr_Type_Src": "S", "Brnd_Name": brand,
                     "Gnrc_Name": gen, "Tot_Clms": clm, "Tot_30day_Fills": fills, "Tot_Day_Suply": days,
                     "Tot_Drug_Cst": cost, "Tot_Benes": benes, "GE65_Tot_Clms": int(clm * 0.8)}
                w.writerow([r.get(c, "") for c in HEADER])
    return d


@pytest.fixture(scope="session")
def spark():
    from glp1.spark import get_spark

    s = get_spark("glp1-tests")
    yield s
    s.stop()


@pytest.fixture(scope="session")
def layers(spark, raw_dir, monkeypatch_session):
    import glp1.config as cfg
    import glp1.pipeline as pl

    monkeypatch_session.setattr(cfg, "RAW_DIR", raw_dir)
    bronze = pl.build_bronze(spark, years=(2022, 2023), write=False)
    silver, quarantine = pl.build_silver(spark, bronze, write=False)
    gold = pl.build_gold(spark, silver, write=False)
    return {"bronze": bronze, "silver": silver, "quarantine": quarantine, "gold": gold}


@pytest.fixture(scope="session")
def monkeypatch_session():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()
