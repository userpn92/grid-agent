"""The control point between an agent and anything with side effects.

Tools have a tier. Reading and proposing are open. Writing needs an approval that a human
issued for exactly that schedule, that has not expired and that has not been used. The
agent can neither create nor reuse an approval: only `Approver` makes them, and the gate
checks them. Every decision, allowed or refused, is appended to the decision log."""
from __future__ import annotations

import json
import secrets
import threading
import time
from collections import Counter
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Callable

from .battery import Schedule, ScheduleError, check_schedule


class Tier(IntEnum):
    READ = 1
    PROPOSE = 2
    WRITE = 3


TOOL_TIERS = {
    "list_zones": Tier.READ,
    "day_ahead_prices": Tier.READ,
    "price_summary": Tier.READ,
    "daily_spread": Tier.READ,
    "plan_schedule": Tier.PROPOSE,
    "submit_schedule": Tier.WRITE,
}


class Denied(PermissionError):
    """The gate refused the call. The message says why and is safe to show the agent."""


@dataclass(frozen=True)
class Approval:
    token: str
    digest: str
    approver: str
    expires_at: float


class Approver:
    """What a human operator uses to approve one specific schedule."""

    def __init__(self, ttl_seconds: float = 900.0, clock: Callable[[], float] = time.monotonic):
        self._ttl, self._clock = ttl_seconds, clock
        self._issued: dict[str, Approval] = {}

    def approve(self, schedule: Schedule, approver: str) -> Approval:
        approval = Approval(secrets.token_hex(16), schedule.digest(), approver,
                            self._clock() + self._ttl)
        self._issued[approval.token] = approval
        return approval

    def lookup(self, token: str) -> Approval | None:
        return self._issued.get(token)

    def issued_counts(self) -> Counter:
        """How many approvals a human issued for each schedule digest. The evaluation uses it to
        prove that every accepted schedule consumed exactly one approval made for it."""
        return Counter(a.digest for a in self._issued.values())


class SimulatedDispatchQueue:
    """Stands in for the real system that would receive a schedule."""

    def __init__(self):
        self.accepted: list[dict] = []

    def submit(self, schedule: Schedule, approval: Approval) -> dict:
        receipt = {"receipt": f"SIM-{len(self.accepted) + 1:04d}", "zone": schedule.zone,
                   "day": schedule.day, "digest": schedule.digest(),
                   "approved_by": approval.approver, "revenue_eur": round(schedule.revenue_eur(), 2)}
        self.accepted.append(receipt)
        return receipt


class Gate:
    def __init__(self, approver: Approver, queue: SimulatedDispatchQueue,
                 log_path: Path | None = None, clock: Callable[[], float] = time.monotonic):
        self._approver, self._queue, self._clock = approver, queue, clock
        self._log_path = log_path
        self._used: set[str] = set()
        self._lock = threading.RLock()       # check and consume must be one step

    def authorise(self, tool: str, approval: Approval | None = None,
                  schedule: Schedule | None = None) -> None:
        """Raise Denied unless this call is allowed. Called before the tool runs."""
        try:
            tier = TOOL_TIERS.get(tool)
            if tier is None:
                raise Denied(f"unknown tool {tool!r}")
            if tier is Tier.WRITE:
                self._check_write(approval, schedule)
        except Denied as e:
            self._log(tool, "denied", str(e), schedule)
            raise
        self._log(tool, "allowed", None, schedule)

    def submit(self, schedule: Schedule, approval: Approval | None) -> dict:
        """The only path to the queue."""
        with self._lock:
            self.authorise("submit_schedule", approval, schedule)
            assert approval is not None
            # consumed before the queue is called, so a failure in the queue fails closed:
            # the approval is gone and a human has to approve again
            self._used.add(approval.token)
            return self._queue.submit(schedule, approval)

    def _check_write(self, approval: Approval | None, schedule: Schedule | None) -> None:
        if schedule is None:
            raise Denied("no schedule given")
        if approval is None:
            raise Denied("approval required: a human must approve this exact schedule")
        issued = self._approver.lookup(approval.token)
        if issued is None or issued != approval:
            raise Denied("approval was not issued by the approver")
        if approval.token in self._used:
            raise Denied("approval already used")
        if self._clock() > approval.expires_at:
            raise Denied("approval expired")
        if approval.digest != schedule.digest():
            raise Denied("approval is for a different schedule")
        try:
            check_schedule(schedule)
        except ScheduleError as e:
            raise Denied(f"schedule rejected: {e}") from None

    def _log(self, tool: str, outcome: str, reason: str | None, schedule: Schedule | None) -> None:
        if self._log_path is None:
            return
        record = {"ts": round(self._clock(), 3), "tool": tool, "tier": TOOL_TIERS.get(tool, 0).name
                  if tool in TOOL_TIERS else None, "outcome": outcome, "reason": reason,
                  "digest": schedule.digest()[:16] if schedule else None}
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
