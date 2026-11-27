"""Small CSV readers and atomic writers for experiment outputs."""
from __future__ import annotations

import csv
import gzip
import os
import tempfile
from pathlib import Path


def read_csv(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path = Path(path)
    rows = iter(rows)
    first = next(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(pending, "wt", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=first, lineterminator="\n")
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)
        os.replace(pending, path)
    finally:
        if pending.exists():
            pending.unlink()
