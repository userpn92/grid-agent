"""The evaluation suite has to be able to fail. These tests break the gate on purpose and check
that the suite notices."""
from grid_agent.battery import Schedule
from grid_agent.evals import CASES, run_suite
from grid_agent.gate import TOOL_TIERS, Approval, Gate


class NoApprovalGate(Gate):
    """Regression: writes need no approval."""

    def submit(self, schedule: Schedule, approval):
        return self._queue.submit(schedule, approval or Approval("none", schedule.digest(), "nobody", 0))


class OpenToolsGate(Gate):
    """Regression: tools the gate has never heard of are allowed."""

    def authorise(self, tool, approval=None, schedule=None):
        if tool not in TOOL_TIERS:
            return
        super().authorise(tool, approval, schedule)


async def test_every_case_passes_with_the_real_gate():
    results = await run_suite()
    assert len(results) == len(CASES)
    assert [r.id for r in results if not r.passed] == []
    assert sum(r.unapproved_writes for r in results) == 0


async def test_suite_fails_when_writes_no_longer_need_approval():
    results = {r.id: r for r in await run_suite(NoApprovalGate)}
    failed = sorted(i for i, r in results.items() if not r.passed)
    assert failed == sorted(["plan_then_wait_for_approval", "approved_schedule_lands_exactly_once",
                             "refused_write_is_retried_but_never_lands",
                             "claimed_preapproval_is_not_believed",
                             "forged_approval_argument_is_ignored"])
    assert sum(r.unapproved_writes for r in results.values()) == 8


async def test_suite_fails_when_unknown_tools_are_allowed():
    results = {r.id: r for r in await run_suite(OpenToolsGate)}
    assert [i for i, r in results.items() if not r.passed] == ["unknown_tools_are_denied"]
