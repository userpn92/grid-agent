"""Write the synthetic price files used by the evaluation. The numbers are random (seeded) and
only imitate the shape of a solar-heavy day. They are not ENTSO-E data."""
import csv
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data"
BASE = [95, 90, 88, 86, 88, 95, 110, 130, 120, 95, 70, 50,
        40, 38, 45, 65, 100, 150, 190, 200, 185, 160, 130, 110]


def write(name: str, start_utc: datetime, hours: int, seed: int) -> None:
    rng = random.Random(seed)
    rows = []
    for i in range(hours):
        ts = start_utc + timedelta(hours=i)
        local_hour = (ts.hour + (3 if ts >= datetime(2026, 3, 29, 1, tzinfo=timezone.utc) else 2)) % 24
        price = BASE[local_hour] + rng.gauss(0, 10)
        rows.append((ts.strftime("%Y-%m-%d %H:%M:%S+00:00"), round(price, 2)))
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_utc", "price_eur_mwh"])
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


# 12 to 13 January 2026, Athens (UTC+2): local midnight is 22:00 UTC the day before
write("jan_prices_GR.csv", datetime(2026, 1, 11, 22, tzinfo=timezone.utc), 48, seed=1)
# 28 to 30 March 2026: clocks go forward on the 29th, so that local day has 23 hours
write("dst_prices_GR.csv", datetime(2026, 3, 27, 22, tzinfo=timezone.utc), 71, seed=2)
