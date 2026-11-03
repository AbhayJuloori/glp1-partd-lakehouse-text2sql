"""Source files, GLP-1 drug list and lakehouse locations.

Source: CMS Medicare Part D Prescribers by Provider and Drug, one CSV per
data year. Each row is one prescriber x brand x generic for the year; CMS
drops rows with fewer than 11 claims and blanks beneficiary counts under 11.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = Path(os.environ.get("GLP1_RAW_DIR", REPO_ROOT / "data" / "raw"))
LAKE_DIR = Path(os.environ.get("GLP1_LAKE_DIR", REPO_ROOT / "data" / "lakehouse"))

YEARS = tuple(int(y) for y in os.environ.get("GLP1_YEARS", "2019,2020,2021,2022,2023").split(","))

# data.cms.gov distribution URLs (release RY24 for 2019-2022, RY25 for 2023)
SOURCE_URLS = {
    2019: "https://data.cms.gov/sites/default/files/2024-05/129e7c21-d492-425b-be03-d2e59d933ab6/MUP_DPR_RY24_P04_V10_DY19_NPIBN.csv",
    2020: "https://data.cms.gov/sites/default/files/2024-05/75fecc51-c9e8-4904-b570-9da9dc101721/MUP_DPR_RY24_P04_V10_DY20_NPIBN.csv",
    2021: "https://data.cms.gov/sites/default/files/2024-05/43359391-e7fa-40b9-9bd4-5dc295e18712/MUP_DPR_RY24_P04_V10_DY21_NPIBN.csv",
    2022: "https://data.cms.gov/sites/default/files/2024-05/18f82097-61a6-4889-9941-9a0b6ad7523c/MUP_DPR_RY24_P04_V10_DY22_NPIBN.csv",
    2023: "https://data.cms.gov/sites/default/files/2025-04/0d5915ce-002c-4d87-bde8-24ffb08bb6cc/MUP_DPR_RY25_P04_V10_DY23_NPIBN.csv",
}

# GLP-1 receptor agonists, matched on the generic name (brand names change year to year).
# Fixed-ratio insulin combinations are kept but labeled so they can be excluded.
GLP1_MOLECULES = {
    "semaglutide": "Semaglutide",
    "tirzepatide": "Tirzepatide",
    "liraglutide": "Liraglutide",
    "dulaglutide": "Dulaglutide",
    "exenatide": "Exenatide",
    "lixisenatide": "Lixisenatide",
    "albiglutide": "Albiglutide",
}
INSULIN_COMBO_MARKERS = ("insulin",)


def raw_file(year: int) -> Path:
    return RAW_DIR / f"partd_{year}.csv"


def table_path(layer: str, name: str) -> str:
    return str(LAKE_DIR / layer / name)


def write_table(df, layer: str, name: str, partition_by: list[str] | None = None) -> None:
    w = df.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
    if partition_by:
        w = w.partitionBy(*partition_by)
    w.save(table_path(layer, name))


def read_table(spark, layer: str, name: str):
    return spark.read.format("delta").load(table_path(layer, name))
