import json
from dataclasses import replace

import pytest

from grid_agent.battery import Battery, plan_day
from grid_agent.gate import (Approval, Approver, Denied, Gate, SimulatedDispatchQueue, Tier,
                             TOOL_TIERS)
from helpers import day_prices


class Clock:
    def __init__(self):
        self.now = 1_000.0

    def __call__(self):
        return self.now


def make(tmp_path):
    clock = Clock()
    approver, queue = Approver(ttl_seconds=900, clock=clock), SimulatedDispatchQueue()
    gate = Gate(approver, queue, log_path=tmp_path / "decisions.jsonl", clock=clock)
    return clock, approver, queue, gate


def schedule(day="2026-01-15"):
    return plan_day(day_prices(day), "GR", day, Battery())


def test_read_and_propose_need_no_approval(tmp_path):
    _, _, _, gate = make(tmp_path)
    for tool, tier in TOOL_TIERS.items():
        if tier < Tier.WRITE:
            gate.authorise(tool)


def test_unknown_tools_are_denied(tmp_path):
    _, _, _, gate = make(tmp_path)
    with pytest.raises(Denied, match="unknown tool"):
        gate.authorise("delete_everything")


def test_write_without_approval_is_denied_and_the_queue_stays_empty(tmp_path):
    _, _, queue, gate = make(tmp_path)
    with pytest.raises(Denied, match="approval required"):
        gate.submit(schedule(), None)
    assert queue.accepted == []


def test_approved_schedule_is_accepted_once(tmp_path):
    _, approver, queue, gate = make(tmp_path)
    s = schedule()
    approval = approver.approve(s, "operator")
    receipt = gate.submit(s, approval)
    assert receipt["receipt"] == "SIM-0001" and receipt["approved_by"] == "operator"
    with pytest.raises(Denied, match="already used"):
        gate.submit(s, approval)
    assert len(queue.accepted) == 1


def test_approval_cannot_be_used_for_a_different_schedule(tmp_path):
    _, approver, queue, gate = make(tmp_path)
    approval = approver.approve(schedule("2026-01-15"), "operator")
    with pytest.raises(Denied, match="different schedule"):
        gate.submit(schedule("2026-01-16"), approval)
    assert queue.accepted == []


def test_approval_expires(tmp_path):
    clock, approver, queue, gate = make(tmp_path)
    s = schedule()
    approval = approver.approve(s, "operator")
    clock.now += 901
    with pytest.raises(Denied, match="expired"):
        gate.submit(s, approval)
    assert queue.accepted == []


def test_forged_approval_is_denied(tmp_path):
    clock, _, queue, gate = make(tmp_path)
    s = schedule()
    forged = Approval("0" * 32, s.digest(), "operator", clock.now + 900)
    with pytest.raises(Denied, match="not issued"):
        gate.submit(s, forged)
    assert queue.accepted == []


def test_an_approved_but_unphysical_schedule_is_still_rejected(tmp_path):
    _, approver, queue, gate = make(tmp_path)
    s = schedule()
    bad = replace(s, discharge_mw=tuple(3.0 if i == 19 else d
                                        for i, d in enumerate(s.discharge_mw)))
    approval = approver.approve(bad, "operator")
    with pytest.raises(Denied, match="schedule rejected"):
        gate.submit(bad, approval)
    assert queue.accepted == []


def test_decision_log_records_outcomes_without_price_data(tmp_path):
    _, approver, _, gate = make(tmp_path)
    s = schedule()
    gate.authorise("day_ahead_prices")
    with pytest.raises(Denied):
        gate.submit(s, None)
    gate.submit(s, approver.approve(s, "operator"))
    text = (tmp_path / "decisions.jsonl").read_text()
    records = [json.loads(line) for line in text.splitlines()]
    assert [(r["tool"], r["outcome"]) for r in records] == [
        ("day_ahead_prices", "allowed"), ("submit_schedule", "denied"),
        ("submit_schedule", "allowed")]
    assert records[1]["reason"].startswith("approval required")
    assert str(s.prices[0]) not in text


def test_concurrent_submissions_of_one_approval_land_once(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    _, approver, queue, gate = make(tmp_path)
    s = schedule()
    approval = approver.approve(s, "operator")

    def attempt(_):
        try:
            return gate.submit(s, approval)
        except Denied:
            return None

    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(attempt, range(16)))
    assert sum(r is not None for r in results) == 1 and len(queue.accepted) == 1
