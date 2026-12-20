"""CSV output for benchmark results (UTF-8 with BOM, atomic writes)."""

from __future__ import annotations

import csv
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

logger = logging.getLogger(__name__)

# BOM so Excel shows "±" correctly; pandas/csv read it with "utf-8-sig".
CSV_ENCODING = "utf-8-sig"


def write_csv(path: Path, columns: Sequence[str], rows: Iterable[Dict[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding=CSV_ENCODING) as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp.replace(path)
    return path


def append_csv(path: Path, columns: Sequence[str], rows: Sequence[Dict[str, Any]]) -> Path:
    """Append rows to a cumulative CSV.

    If the existing file has a different header, the rows go to a dated
    sibling instead of corrupting it. Returns the file written.
    """
    path = Path(path)
    if not path.exists():
        return write_csv(path, columns, rows)
    with open(path, newline="", encoding=CSV_ENCODING) as f:
        header = next(csv.reader(f), [])
    if header != list(columns):
        alt = path.with_name(f"{path.stem}_{datetime.now():%Y%m%d%H%M%S}{path.suffix}")
        logger.warning("%s has an older header; writing %s instead", path.name, alt.name)
        return write_csv(alt, columns, rows)
    with open(path, "a", newline="", encoding=CSV_ENCODING) as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        for row in rows:
            writer.writerow(row)
    return path


def read_csv(path: Path) -> list:
    with open(path, newline="", encoding=CSV_ENCODING) as f:
        return list(csv.DictReader(f))
