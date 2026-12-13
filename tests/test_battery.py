from dataclasses import replace

import pytest

from grid_agent.battery import (Battery, IncompleteData, ScheduleError, check_schedule,
                                plan_day)
from helpers import day_prices

B = Battery()


def test_plan_is_physically_valid_and_profitable():
    s = plan_day(day_prices("2026-01-15"), "GR", "2026-01-15", B)
    trace = check_schedule(s)
    assert len(trace) == 24 and s.revenue_eur() > 0
    assert abs(trace[-1] - B.soc_start_mwh) < 1e-4


@pytest.mark.parametrize("day,hours", [("2026-03-29", 23), ("2026-10-25", 25)])
def test_clock_change_days(day, hours):
    s = plan_day(day_prices(day), "GR", day, B)
    assert len(s.starts) == hours
    check_schedule(s)


def test_missing_prices_are_refused():
    p = day_prices("2026-01-15")
    with pytest.raises(IncompleteData):
        plan_day(p.drop(p.index[5:8]), "GR", "2026-01-15", B)
    with pytest.raises(IncompleteData):
        plan_day(p.iloc[0:0], "GR", "2026-01-15", B)
    with pytest.raises(IncompleteData):
        plan_day(p.iloc[2:], "GR", "2026-01-15", B)  # does not start at midnight


def test_high_degradation_cost_means_no_dispatch():
    s = plan_day(day_prices("2026-01-15"), "GR", "2026-01-15",
                 Battery(degradation_eur_per_mwh=500))
    assert sum(s.discharge_mw) < 1e-6 and sum(s.charge_mw) < 1e-6


def base_schedule():
    return plan_day(day_prices("2026-01-15"), "GR", "2026-01-15", B)


def halve_last_discharge(s):
    last = max(i for i, d in enumerate(s.discharge_mw) if d > 1e-6)
    return tuple(d / 2 if i == last else d for i, d in enumerate(s.discharge_mw))


@pytest.mark.parametrize("change,message", [
    (lambda s: replace(s, discharge_mw=tuple(3.0 if i == 19 else d
                                            for i, d in enumerate(s.discharge_mw))),
     "power above"),
    (lambda s: replace(s, charge_mw=tuple(1.0 if i < 8 else c
                                         for i, c in enumerate(s.charge_mw))),
     "state of charge"),
    (lambda s: replace(s, charge_mw=tuple(0.5 for _ in s.charge_mw),
                       discharge_mw=tuple(0.5 for _ in s.discharge_mw)),
     "at once"),
    (lambda s: replace(s, discharge_mw=halve_last_discharge(s)), "starting state of charge"),
    (lambda s: replace(s, charge_mw=s.charge_mw[:-1]), "differ in length"),
])
def test_unphysical_schedules_are_rejected(change, message):
    with pytest.raises(ScheduleError, match=message):
        check_schedule(change(base_schedule()))


def test_negative_price_days_never_charge_and_discharge_at_once():
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(7)
    for _ in range(20):
        base = day_prices("2026-01-15")
        p = pd.Series(rng.uniform(-80, 120, len(base)), index=base.index)
        s = plan_day(p, "GR", "2026-01-15", B)
        check_schedule(s)
        assert all(not (c > 1e-6 and d > 1e-6) for c, d in zip(s.charge_mw, s.discharge_mw))


def test_digest_covers_the_prices():
    s = plan_day(day_prices("2026-01-15"), "GR", "2026-01-15", B)
    other = replace(s, prices=tuple(x + 1 for x in s.prices))
    assert s.digest() != other.digest()


def test_duplicates_and_extra_points_are_refused():
    p = day_prices("2026-01-15")
    import pandas as pd
    with pytest.raises(IncompleteData):
        plan_day(pd.concat([p, p.iloc[:1]]).sort_index(), "GR", "2026-01-15", B)
    with pytest.raises(IncompleteData):
        plan_day(p.tz_localize(None), "GR", "2026-01-15", B)
