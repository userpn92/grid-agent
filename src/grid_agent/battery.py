"""Battery model, schedule type, a day-ahead planner and the physical check of a schedule."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

TOL = 1e-6
SUPPORTED_STEPS_MINUTES = (15, 30, 60)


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
        """Fingerprint of everything an approval is bound to: the dispatch, the prices it was
        planned on (so the revenue the operator saw), and the battery."""
        body = {"zone": self.zone, "day": self.day, "starts": self.starts, "dt": self.dt_hours,
                "c": [round(x, 6) for x in self.charge_mw],
                "d": [round(x, 6) for x in self.discharge_mw],
                "p": [round(x, 4) for x in self.prices],
                "battery": asdict(self.battery)}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def revenue_eur(self) -> float:
        c, d, p = map(np.asarray, (self.charge_mw, self.discharge_mw, self.prices))
        net = (p * (d - c) - self.battery.degradation_eur_per_mwh * d) * self.dt_hours
        return float(net.sum())


def require_complete_day(prices: pd.Series, day: str) -> float:
    """Return the step length in hours, or raise if the prices are not exactly the grid of one
    local day: right start, one regular step, no gaps, no duplicates, no extra points. A day
    with a clock change has 23 or 25 hours of steps."""
    if prices.empty:
        raise IncompleteData(f"no prices for {day}")
    if prices.index.tz is None:
        raise IncompleteData("prices must carry a time zone")
    if prices.isna().any():
        raise IncompleteData(f"prices for {day} contain missing values")
    if len(prices) < 2:
        raise IncompleteData(f"only one price for {day}")
    step = prices.index.to_series().diff().dropna().mode().iloc[0]
    minutes = int(step.total_seconds() // 60)
    if minutes not in SUPPORTED_STEPS_MINUTES:
        raise IncompleteData(f"unsupported resolution of {minutes} minutes for {day}")
    lo = pd.Timestamp(day, tz=prices.index.tz)
    hi = pd.Timestamp(pd.Timestamp(day) + pd.Timedelta(days=1), tz=prices.index.tz)
    expected = pd.date_range(lo.tz_convert("UTC"), hi.tz_convert("UTC"), freq=step,
                             inclusive="left")
    if not prices.index.tz_convert("UTC").equals(expected):
        raise IncompleteData(
            f"prices for {day} are not the regular {minutes}-minute grid of the day: "
            f"{len(prices)} points, {len(expected)} expected")
    return step.total_seconds() / 3600


def plan_day(prices: pd.Series, zone: str, day: str, battery: Battery) -> Schedule:
    """Profit-maximising schedule for one local day at the published prices.

    Solved as a mixed-integer programme so that the battery never charges and discharges in the
    same step. A plain linear programme can do both at negative prices, because the round-trip
    loss then earns money, and the plan it returns cannot be dispatched. The day ends at the
    state of charge it started with."""
    dt = require_complete_day(prices, day)
    price = prices.to_numpy(dtype=float)
    T, b = len(price), battery
    eta = np.sqrt(b.round_trip_eff)
    eye, lag = sparse.eye(T, format="csr"), sparse.eye(T, k=-1, format="csr")
    zeros = sparse.csr_matrix((T, T))

    # variables: charge(T), discharge(T), soc(T), mode(T) with mode 1 = charging
    # soc[t] - soc[t-1] - eta*dt*c[t] + dt*d[t]/eta = 0, soc[-1] = start
    dynamics = sparse.hstack([-eta * dt * eye, dt * eye / eta, eye - lag, zeros], format="csr")
    rhs = np.zeros(T)
    rhs[0] = b.soc_start_mwh
    end_row = sparse.csr_matrix(([1.0], ([0], [3 * T - 1])), shape=(1, 4 * T))
    cycle_row = sparse.csr_matrix(
        np.concatenate([np.zeros(T), np.full(T, dt), np.zeros(2 * T)])[None, :])
    charge_only_if_mode = sparse.hstack([eye, zeros, zeros, -b.power_mw * eye], format="csr")      # c - P*u <= 0
    discharge_only_if_not = sparse.hstack([zeros, eye, zeros, b.power_mw * eye], format="csr")    # d + P*u <= P

    a = sparse.vstack([dynamics, end_row, cycle_row, charge_only_if_mode, discharge_only_if_not],
                      format="csr")
    lb = np.concatenate([rhs, [b.soc_start_mwh], [-np.inf], np.full(T, -np.inf), np.full(T, -np.inf)])
    ub = np.concatenate([rhs, [b.soc_start_mwh], [b.cycles_per_day * b.usable_mwh],
                         np.zeros(T), np.full(T, b.power_mw)])
    cost = np.concatenate([price * dt, -(price - b.degradation_eur_per_mwh) * dt, np.zeros(2 * T)])
    lower = np.concatenate([np.zeros(2 * T), np.full(T, b.soc_min * b.energy_mwh), np.zeros(T)])
    upper = np.concatenate([np.full(2 * T, b.power_mw), np.full(T, b.soc_max * b.energy_mwh),
                            np.ones(T)])
    integrality = np.concatenate([np.zeros(3 * T), np.ones(T)])
    res = milp(cost, constraints=LinearConstraint(a, lb, ub), integrality=integrality,
               bounds=Bounds(lower, upper), options={"time_limit": 30})
    if res.x is None:
        raise RuntimeError(f"planner failed: {res.message}")
    charge, discharge = np.clip(res.x[:T], 0, None), np.clip(res.x[T:2 * T], 0, None)
    charge[charge < 1e-9] = 0.0
    discharge[discharge < 1e-9] = 0.0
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
