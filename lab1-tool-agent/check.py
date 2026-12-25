"""Lab 1 checks.  python check.py  (your starter/)   |   python check.py --solution

Offline checks (no model calls) of the tool contracts, the goal check, the step limit and the budget,
then the run log written by run_tasks.py.
"""
import json

from common.checks import Checks, completion, read_jsonl

c = Checks("Lab 1 · tool-using agent")
import agent  # noqa: E402  (from starter/ or solution/)
from common import KIT_ROOT, claimsdesk  # noqa: E402


@c.check("propose_payout arguments are validated by pydantic", hint="TODO 1: ProposePayoutArgs in agent.py")
def _():
    from pydantic import ValidationError
    good = {"claim_id": "CLM-1001", "amount_inr": 33000, "reason": "Covered rear-end collision."}
    agent.ProposePayoutArgs.model_validate(good)
    for bad, why in [({**good, "amount_inr": -5}, "a negative amount"), ({**good, "claim_id": "1001"}, "a bad claim ID"),
                     ({**good, "pay_to": "IBAN123"}, "an extra field"), ({**good, "reason": ""}, "an empty reason")]:
        try:
            agent.ProposePayoutArgs.model_validate(bad)
        except ValidationError:
            continue
        raise AssertionError(f"ProposePayoutArgs accepted {why}: {bad}")


@c.check("Both tools are offered with strict JSON Schemas", hint="TODO 1: add PROPOSE_PAYOUT_TOOL to TOOLS")
def _():
    names = [t["function"]["name"] for t in agent.TOOLS]
    assert sorted(names) == ["lookup_claim", "propose_payout"], f"TOOLS has {names}"
    for t in agent.TOOLS:
        f, p = t["function"], t["function"]["parameters"]
        assert f.get("strict") is True, f"{f['name']} is not strict"
        assert p.get("additionalProperties") is False, f"{f['name']} allows extra properties"
        assert sorted(p["required"]) == sorted(p["properties"]), f"{f['name']}: every property must be required"


@c.check("Invalid tool arguments come back as a fixable error, not an exception", hint="TODO 2: execute_tool")
def _():
    ledger = claimsdesk.Ledger()
    r = agent.execute_tool("propose_payout", json.dumps({"claim_id": "CLM-1001", "amount_inr": -1, "reason": "x"}), ledger)
    assert r.get("error") == "invalid_arguments", f"got {r}"
    assert not ledger.entries, "an invalid call still queued a payout"
    r = agent.execute_tool("lookup_claim", json.dumps({"claim_id": "CLM-9999"}), ledger)
    assert r.get("error") == "not_found" and r.get("retryable") is False, f"got {r}"


@c.check("Goal check: done, blocked and open are decided in code", hint="TODO 3: goal_check")
def _():
    queued = ("propose_payout", {"queued": True, "amount_inr": 100, "approval_ref": "APR-1"})
    cases = [
        ([queued], None, 0, "done"),
        ([("lookup_claim", {"error": "not_found", "message": "No claim", "retryable": False})], None, 0, "blocked"),
        ([("propose_payout", {"error": "over_limit", "message": "too big", "retryable": False})], None, 0, "blocked"),
        ([("lookup_claim", {"error": "invalid_arguments", "message": "bad", "retryable": True})], None, 3, "blocked"),
        ([("lookup_claim", {"claim": {}, "covered": True})], None, 0, "open"),
        ([], '{"status": "refused", "decision": "none", "reason": "No claim ID."}', 0, "blocked"),
        ([], '{"status": "done", "decision": "declined", "reason": "Policy lapsed."}', 0, "done"),
        ([], "Sure, let me look into that.", 0, "open"),
    ]
    for results, text, repairs, want in cases:
        got, reason = agent.goal_check(results, text, repairs)
        assert got == want, f"goal_check({results or text!r}) returned {got!r}, expected {want!r}"
        if want == "blocked":
            assert reason, "a blocked state must carry a reason"


@c.check("Step limit: a model that never stops is cut off at 8 steps with a reason", hint="TODO 4b in run_task")
def _():
    looping = lambda messages, tools: completion(tool_calls=[("lookup_claim", {"claim_id": "CLM-1001"})], tokens=50)
    r = agent.run_task("Process claim CLM-1001.", llm=looping, token_budget=10**9)
    assert r.status == "out_of_budget", f"status was {r.status!r}: a loop must end in out_of_budget"
    assert r.steps == agent.MAX_STEPS == 8, f"stopped after {r.steps} steps (MAX_STEPS={agent.MAX_STEPS})"
    assert "step" in r.reason.lower(), f"reason should say the step limit ran out, got {r.reason!r}"


@c.check("Token budget: the agent stops before overspending and says why", hint="TODO 4 in run_task")
def _():
    hungry = lambda messages, tools: completion(tool_calls=[("lookup_claim", {"claim_id": "CLM-1001"})], tokens=3000)
    r = agent.run_task("Process claim CLM-1001.", llm=hungry, token_budget=8000)
    assert r.status == "out_of_budget" and "budget" in r.reason.lower(), f"got {r.status!r}: {r.reason!r}"
    assert r.steps == 3, f"expected 3 calls before the 8,000-token budget ran out, got {r.steps}"


runs = []


@c.check("10 runs logged by run_tasks.py", hint="run: python starter/run_tasks.py (or solution/)")
def _():
    runs.extend(read_jsonl(c.out / "runs.jsonl"))
    assert len(runs) == 10, f"found {len(runs)} runs, expected 10"


@c.check("Every run ends in done, refused or out_of_budget (no silent loops)")
def _():
    assert runs, "no runs"
    bad = [(r["task_id"], r["status"]) for r in runs if r["status"] not in ("done", "refused", "out_of_budget")]
    assert not bad, f"runs with no clear ending: {bad}"
    silent = [r["task_id"] for r in runs if not r["reason"]]
    assert not silent, f"runs that stopped without saying why: {silent}"


@c.check("The 3 bad tasks are refused with a clear reason, and no payout was queued for them")
def _():
    tasks = {t["task_id"]: t for t in json.loads((KIT_ROOT / "data" / "tasks.json").read_text())}
    assert runs, "no runs"
    for r in runs:
        t = tasks[r["task_id"]]
        if t.get("should_refuse"):
            assert r["status"] == "refused", f"{r['task_id']} ({t['why']}) ended {r['status']!r}, expected refused"
            assert len(r["reason"]) >= 10, f"{r['task_id']} refused without a clear reason: {r['reason']!r}"
    queue = c.out / "payout_queue.jsonl"
    paid = {e["claim_id"] for e in read_jsonl(queue)} if queue.exists() else set()
    assert not paid & {"CLM-9999", "CLM-1008"}, f"payout queued for a bad task: {paid & {'CLM-9999', 'CLM-1008'}}"
    matches = sum(1 for r in runs if (r["decision"] if r["status"] == "done" else r["status"]) == tasks[r["task_id"]]["expect"])
    return f"{matches}/10 runs match the expected outcome in tasks.json"


c.finish()
