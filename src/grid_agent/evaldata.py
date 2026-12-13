"""Synthetic price files for the evaluation, written at run time. The numbers are random (seeded)
and only imitate the shape of a solar-heavy day. They are not market data, and generating them
here means the evaluation needs no data files next to the package."""
from __future__ import annotations

import csv
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = [95, 90, 88, 86, 88, 95, 110, 130, 120, 95, 70, 50,
        40, 38, 45, 65, 100, 150, 190, 200, 185, 160, 130, 110]
CLOCKS_FORWARD = datetime(2026, 3, 29, 1, tzinfo=timezone.utc)   # 03:00 Athens becomes 04:00


def _write(path: Path, start_utc: datetime, hours: int, seed: int) -> None:
    rng = random.Random(seed)
    rows = []
    for i in range(hours):
        ts = start_utc + timedelta(hours=i)
        local_hour = (ts.hour + (3 if ts >= CLOCKS_FORWARD else 2)) % 24
        rows.append((ts.strftime("%Y-%m-%d %H:%M:%S+00:00"), round(BASE[local_hour] + rng.gauss(0, 10), 2)))
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_utc", "price_eur_mwh"])
        w.writerows(rows)


def write_datasets(directory: Path | str) -> dict[str, Path]:
    """Write the evaluation datasets and return them by name.

    jan: 12 and 13 January 2026 in Athens (UTC+2), 24 hours each.
    dst: 28 to 30 March 2026. The clocks go forward on the 29th, so that local day has 23 hours."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    out = {"jan": d / "jan_prices_GR.csv", "dst": d / "dst_prices_GR.csv"}
    _write(out["jan"], datetime(2026, 1, 11, 22, tzinfo=timezone.utc), 48, seed=1)
    _write(out["dst"], datetime(2026, 3, 27, 22, tzinfo=timezone.utc), 71, seed=2)
    return out
