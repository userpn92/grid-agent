"""Battery model, schedule type, a day-ahead planner and the physical check of a schedule."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

TOL = 1e-6


class ScheduleError(ValueError):
    """The schedule breaks a physical limit."""


class IncompleteData(ValueError):
    """The prices do not cover the whole local day."""


@dataclass(frozen=True)
class Battery:
    power_mw: float = 1.0
    energy_mwh: float = 2.0
    round_trip_eff: float = 0.87
    soc_min: float = 0.05
    soc_max: float = 0.95
    soc_start_frac: float = 0.5
    cycles_per_day: float = 1.0
    degradation_eur_per_mwh: float = 0.0

    @property
    def soc_start_mwh(self) -> float:
        return self.soc_start_frac * self.energy_mwh

    @property
    def usable_mwh(self) -> float:
        return (self.soc_max - self.soc_min) * self.energy_mwh


@dataclass(frozen=True)
class Schedule:
    """Charge and discharge power in MW for each step of one local day."""
    zone: str
    day: str
    starts: tuple[str, ...]
    dt_hours: float
    charge_mw: tuple[float, ...]
    discharge_mw: tuple[float, ...]
    prices: tuple[float, ...]
    battery: Battery

    def digest(self) -> str:
        """Fingerprint of everything an approval must be bound to."""
        body = {"zone": self.zone, "day": self.day, "starts": self.starts, "dt": self.dt_hours,
                "c": [round(x, 6) for x in self.charge_mw],
                "d": [round(x, 6) for x in self.discharge_mw],
                "battery": asdict(self.battery)}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def revenue_eur(self) -> float:
        c, d, p = map(np.asarray, (self.charge_mw, self.discharge_mw, self.prices))
        net = (p * (d - c) - self.battery.degradation_eur_per_mwh * d) * self.dt_hours
        return float(net.sum())


def require_complete_day(prices: pd.Series, day: str) -> float:
    """Return the step length in hours, or raise if the local day has gaps or extra points."""
    if prices.empty:
        raise IncompleteData(f"no prices for {day}")
    tz = prices.index.tz
    lo = pd.Timestamp(day, tz=tz)
    hi = pd.Timestamp(pd.Timestamp(day) + pd.Timedelta(days=1), tz=tz)
    steps = prices.index.to_series().diff().dropna()
    if steps.empty:
        raise IncompleteData(f"only one price for {day}")
    step = steps.mode().iloc[0]
    expected = int((hi - lo) / step)  # 23 or 25 hours on a clock-change day
    if len(prices) != expected or prices.index[0] != lo or prices.isna().any():
        raise IncompleteData(f"prices for {day} are incomplete: {len(prices)} of {expected}")
    return step.total_seconds() / 3600


def plan_day(prices: pd.Series, zone: str, day: str, battery: Battery) -> Schedule:
    """Profit-maximising schedule for one local day at the published prices.

    The battery ends the day at the state of charge it started with."""
    dt = require_complete_day(prices, day)
    price = prices.to_numpy(dtype=float)
    T, b = len(price), battery
    eta = np.sqrt(b.round_trip_eff)
    eye, lag = sparse.eye(T, format="csr"), sparse.eye(T, k=-1, format="csr")
    a_eq = sparse.hstack([-eta * dt * eye, dt * eye / eta, eye - lag], format="csr")
    b_eq = np.zeros(T)
    b_eq[0] = b.soc_start_mwh
    end = sparse.csr_matrix(([1.0], ([0], [3 * T - 1])), shape=(1, 3 * T))
    a_eq = sparse.vstack([a_eq, end], format="csr")
    b_eq = np.append(b_eq, b.soc_start_mwh)
    a_ub = sparse.csr_matrix(np.concatenate([np.zeros(T), np.full(T, dt), np.zeros(T)])[None, :])
    cost = np.concatenate([price * dt, -(price - b.degradation_eur_per_mwh) * dt, np.zeros(T)])
    bounds = ([(0, b.power_mw)] * (2 * T)
              + [(b.soc_min * b.energy_mwh, b.soc_max * b.energy_mwh)] * T)
    res = linprog(cost, A_ub=a_ub, b_ub=[b.cycles_per_day * b.usable_mwh], A_eq=a_eq,
                  b_eq=b_eq, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"planner failed: {res.message}")
    charge, discharge = np.clip(res.x[:T], 0, None), np.clip(res.x[T:2 * T], 0, None)
    # the optimiser may charge and discharge in the same step when prices are equal; net it out
    both = np.minimum(charge, discharge)
    charge, discharge = charge - both, discharge - both
    return Schedule(zone=zone, day=day, starts=tuple(ts.isoformat() for ts in prices.index),
                    dt_hours=dt, charge_mw=tuple(float(x) for x in charge),
                    discharge_mw=tuple(float(x) for x in discharge),
                    prices=tuple(float(x) for x in price), battery=b)


def check_schedule(s: Schedule) -> list[float]:
    """Walk the state of charge through the schedule. Returns it, or raises ScheduleError."""
    b, eta = s.battery, np.sqrt(s.battery.round_trip_eff)
    if not (len(s.starts) == len(s.charge_mw) == len(s.discharge_mw)):
        raise ScheduleError("charge, discharge and time steps differ in length")
    soc, trace = b.soc_start_mwh, []
    for i, (c, d) in enumerate(zip(s.charge_mw, s.discharge_mw)):
        if c < -TOL or d < -TOL:
            raise ScheduleError(f"step {i}: negative power")
        if c > b.power_mw + TOL or d > b.power_mw + TOL:
            raise ScheduleError(f"step {i}: power above the {b.power_mw} MW limit")
        if c > TOL and d > TOL:
            raise ScheduleError(f"step {i}: charging and discharging at once")
        soc += (eta * c - d / eta) * s.dt_hours
        if soc < b.soc_min * b.energy_mwh - TOL or soc > b.soc_max * b.energy_mwh + TOL:
            raise ScheduleError(f"step {i}: state of charge {soc:.3f} MWh outside its limits")
        trace.append(soc)
    if abs(soc - b.soc_start_mwh) > 1e-4:
        raise ScheduleError("the day does not end at the starting state of charge")
    if sum(s.discharge_mw) * s.dt_hours > b.cycles_per_day * b.usable_mwh + TOL:
        raise ScheduleError("more discharge than the daily cycle limit allows")
    return trace
