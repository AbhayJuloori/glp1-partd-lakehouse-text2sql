"""Download the CMS Part D Prescribers by Provider and Drug CSVs (about 3.6 GB per year).

data.cms.gov rate limits bulk downloads and answers with an HTML "Deny" page,
so each file is checked for the expected header and retried with a pause.

    python scripts/download_data.py
"""

from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from glp1.config import RAW_DIR, SOURCE_URLS, YEARS, raw_file  # noqa: E402


def looks_valid(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1_000_000:
        return False
    with open(path, "rb") as fh:
        return fh.read(11) == b"Prscrbr_NPI"


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for y in YEARS:
        path = raw_file(y)
        for attempt in range(5):
            if looks_valid(path):
                break
            print(f"downloading {y} (attempt {attempt + 1})", flush=True)
            urllib.request.urlretrieve(SOURCE_URLS[y], path)
            if not looks_valid(path):
                time.sleep(120)
        print(f"{y}: {'ok' if looks_valid(path) else 'FAILED'}")
    return 0 if all(looks_valid(raw_file(y)) for y in YEARS) else 1


if __name__ == "__main__":
    sys.exit(main())
