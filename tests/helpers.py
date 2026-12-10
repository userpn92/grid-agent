import pandas as pd

BASE = [95, 90, 88, 86, 88, 95, 110, 130, 120, 95, 70, 50,
        40, 38, 45, 65, 100, 150, 190, 200, 185, 160, 130, 110]


def day_prices(day: str, tz: str = "Europe/Athens") -> pd.Series:
    """Hourly prices for one local day, 23 or 25 values on a clock-change day."""
    lo = pd.Timestamp(day, tz=tz)
    hi = pd.Timestamp(pd.Timestamp(day) + pd.Timedelta(days=1), tz=tz)
    idx = pd.date_range(lo, hi, freq="h", inclusive="left")
    return pd.Series([float(BASE[t.hour]) for t in idx], index=idx)
