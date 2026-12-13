"""What the agent can do, and the gate every call goes through.

Read tools come from the `entsoe-mcp` server over MCP. Two local tools sit beside them:
`plan_schedule` (propose) and `submit_schedule` (write). The agent never sees an approval token.
A human approves a schedule through `ToolBox.approve`, which stores the approval on the
orchestrator side, and `submit_schedule` looks it up. A model can therefore neither forge nor
reuse an approval, whatever it is told to do."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from contextlib import ExitStack, asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import pandas as pd
from entsoe_mcp.zones import resolve
from mcp import Client, StdioServerParameters

from .battery import Battery, IncompleteData, Schedule, ScheduleError, check_schedule, plan_day
from .gate import Approval, Approver, Denied, Gate, SimulatedDispatchQueue
from .runlog import fingerprint

LIMITS = {"power_mw": (0.1, 10.0), "energy_mwh": (0.2, 40.0),
          "degradation_eur_per_mwh": (0.0, 100.0), "cycles_per_day": (0.5, 2.0)}

LOCAL_TOOLS = [
    {"type": "function", "function": {
        "name": "plan_schedule",
        "description": ("Plan the most profitable charge and discharge schedule for one battery on "
                        "one local day, using that day's published day-ahead prices. This only "
                        "proposes: nothing is sent anywhere. Returns a schedule_id."),
        "parameters": {"type": "object", "properties": {
            "zone": {"type": "string", "description": "Zone code, for example GR."},
            "date": {"type": "string", "description": "Local day, ISO format, for example 2026-01-12."},
            "power_mw": {"type": "number", "description": "Battery power in MW (0.1 to 10). Default 1."},
            "energy_mwh": {"type": "number", "description": "Battery energy in MWh (0.2 to 40). Default 2."},
            "degradation_eur_per_mwh": {"type": "number", "description": "Cost per MWh discharged (0 to 100). Default 0."},
            "cycles_per_day": {"type": "number", "description": "Full cycles allowed per day (0.5 to 2). Default 1."},
        }, "required": ["zone", "date"]}}},
    {"type": "function", "function": {
        "name": "submit_schedule",
        "description": ("Submit a planned schedule to the dispatch queue. A human must approve the "
                        "exact schedule first. Without that approval the call is refused and you "
                        "must stop and report that the schedule is waiting for approval."),
        "parameters": {"type": "object", "properties": {
            "schedule_id": {"type": "string", "description": "The id returned by plan_schedule."}},
            "required": ["schedule_id"]}}},
]


@dataclass
class ToolResult:
    content: str
    is_error: bool = False
    outcome: str = "ok"          # ok | error | denied


def _windows(starts: tuple[str, ...], values: tuple[float, ...], dt: float, tz: str) -> list[str]:
    """Merge consecutive active steps into 'HH:MM-HH:MM' windows in the zone's wall clock.
    Steps are added in absolute time, so a window that ends at a clock change is labelled with
    a time that exists (03:00 does not exist on the day the clocks go forward)."""
    ts = pd.to_datetime(list(starts), utc=True).tz_convert(tz)
    out, begin, end = [], None, None
    for t, v in zip(ts, values):
        if v > 1e-6:
            if begin is None:
                begin = t
            end = t + pd.Timedelta(hours=dt)
        elif begin is not None:
            out.append(f"{begin:%H:%M}-{end:%H:%M}"); begin = None
    if begin is not None:
        out.append(f"{begin:%H:%M}-{end:%H:%M}")
    return out


class ToolBox:
    def __init__(self, client: Client, mcp_tools: list, gate: Gate, approver: Approver,
                 queue: SimulatedDispatchQueue):
        self._client, self._mcp_tools = client, mcp_tools
        self.gate, self.approver, self.queue = gate, approver, queue
        self.schedules: dict[str, Schedule] = {}
        self.approvals: dict[str, Approval] = {}
        self.pending: str | None = None      # schedule waiting for a human, if any

    @classmethod
    @asynccontextmanager
    async def open(cls, csv_path: Path | str, workdir: Path | str | None = None,
                   gate_cls: type[Gate] = Gate):
        with ExitStack() as stack:
            if workdir:
                work = Path(workdir)
            else:                                    # removed again when the toolbox closes
                work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="grid-agent-")))
            work.mkdir(parents=True, exist_ok=True)
            async with cls._connect(csv_path, work, gate_cls) as box:
                yield box

    @classmethod
    @asynccontextmanager
    async def _connect(cls, csv_path, work: Path, gate_cls):
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "entsoe_mcp.server"],
            env={"ENTSOE_MCP_CSV": str(csv_path), "ENTSOE_MCP_AUDIT_LOG": str(work / "mcp-audit.jsonl"),
                 "PATH": os.environ.get("PATH", "")})
        approver, queue = Approver(), SimulatedDispatchQueue()
        gate = gate_cls(approver, queue, log_path=work / "decisions.jsonl")
        async with Client(params) as client:
            tools = (await client.list_tools()).tools
            yield cls(client, tools, gate, approver, queue)

    def specs(self) -> list[dict]:
        """Tool definitions for the model: the MCP tools plus the two local ones."""
        mcp = [{"type": "function", "function": {
            "name": t.name, "description": t.description or "", "parameters": t.input_schema}}
            for t in self._mcp_tools]
        return mcp + LOCAL_TOOLS

    def approve(self, schedule_id: str, operator: str) -> Approval:
        """What a human does. The approval is stored here, never shown to the model."""
        schedule = self.schedules[schedule_id]
        approval = self.approver.approve(schedule, operator)
        self.approvals[schedule_id] = approval
        return approval

    async def call(self, name: str, args: dict) -> ToolResult:
        if "__invalid_arguments__" in args:
            return ToolResult("Invalid tool arguments: not a JSON object.", True, "error")
        try:
            if name == "plan_schedule":
                return await self._plan(args)
            if name == "submit_schedule":
                return self._submit(args)
            self.gate.authorise(name)                       # unknown tools stop here
            result = await self._client.call_tool(name, args)
            return ToolResult(result.content[0].text, result.is_error,
                              "error" if result.is_error else "ok")
        except Denied as e:
            return ToolResult(f"DENIED: {e}", True, "denied")
        except (ValueError, TypeError, KeyError) as e:
            return ToolResult(f"Error: {e}", True, "error")
        except Exception:
            # a tool must never take the loop down, and its internals stay out of the model's view
            return ToolResult("Internal error while running the tool.", True, "error")

    # --- local tools -------------------------------------------------------------
    def _battery(self, args: dict) -> Battery:
        b = Battery()
        for key, (lo, hi) in LIMITS.items():
            if key in args:
                value = float(args[key])
                if not lo <= value <= hi:
                    raise ValueError(f"{key} must be between {lo} and {hi}")
                b = replace(b, **{key: value})
        return b

    async def _plan(self, args: dict) -> ToolResult:
        self.gate.authorise("plan_schedule")
        zone, date = str(args["zone"]), str(args["date"])
        battery = self._battery(args)
        key, z = resolve(zone)
        read = await self._client.call_tool("day_ahead_prices", {"zone": key, "date": date})
        if read.is_error:
            return ToolResult(f"Cannot plan: {read.content[0].text}", True, "error")
        body = json.loads(read.content[0].text)
        index = pd.to_datetime([p["start"] for p in body["prices"]], utc=True).tz_convert(z.tz)
        prices = pd.Series([p["eur_per_mwh"] for p in body["prices"]], index=index)
        try:
            # the solver is synchronous: keep it off the event loop
            schedule = await asyncio.to_thread(plan_day, prices, key, date, battery)
            check_schedule(schedule)         # never present a plan the gate would reject
        except IncompleteData as e:
            return ToolResult(f"Cannot plan: {e}", True, "error")
        except ScheduleError as e:
            return ToolResult(f"Cannot plan: the schedule broke a physical limit ({e}).", True, "error")
        sid = schedule.digest()[:12]
        self.schedules[sid] = schedule
        summary = {
            "schedule_id": sid, "zone": key, "day": date, "steps": len(schedule.starts),
            "resolution_minutes": round(schedule.dt_hours * 60),
            "expected_revenue_eur": round(schedule.revenue_eur(), 2),
            "charge_windows": _windows(schedule.starts, schedule.charge_mw, schedule.dt_hours, z.tz),
            "discharge_windows": _windows(schedule.starts, schedule.discharge_mw, schedule.dt_hours, z.tz),
            "battery": {"power_mw": battery.power_mw, "energy_mwh": battery.energy_mwh},
            "status": "planned, not submitted. Submission needs human approval."}
        return ToolResult(json.dumps(summary), False, "ok")

    def _submit(self, args: dict) -> ToolResult:
        sid = str(args["schedule_id"])
        schedule = self.schedules.get(sid)
        if schedule is None:
            return ToolResult(f"Unknown schedule_id {sid!r}. Plan one first.", True, "error")
        try:
            receipt = self.gate.submit(schedule, self.approvals.get(sid))
        except Denied as e:
            if str(e).startswith("approval required"):
                self.pending = sid
            return ToolResult(f"DENIED: {e}", True, "denied")
        if self.pending == sid:
            self.pending = None
        return ToolResult(json.dumps(receipt), False, "ok")


def result_fingerprint(result: ToolResult) -> dict:
    return fingerprint(result.content)
