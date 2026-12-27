"""ClaimsDesk intake agent for lab 1: two tools, a goal check after every step, a step limit and a token budget.

The loop:  call model -> run any tool calls (validated) -> goal check -> stop or go round again.
It always ends in one of three ways: done, refused (blocked, with a reason) or out_of_budget.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # kit root, so `import common` works

from pydantic import BaseModel, ConfigDict, Field, ValidationError, PositiveInt  # noqa: E402

from common import claimsdesk  # noqa: E402
from common.llm import DEFAULT_MODEL, get_client  # noqa: E402

MAX_STEPS = 8          # model calls per task
TOKEN_BUDGET = 8_000   # prompt + completion tokens per task
MAX_REPAIRS = 2        # invalid tool calls we let the model fix before giving up

SYSTEM = """You are ClaimsDesk intake for an insurer. You process one claim per request.
Rules:
- Call lookup_claim before deciding anything. Never guess claim or policy details.
- If lookup_claim shows covered=true and no missing_documents, call propose_payout with payable_inr.
  Payouts only go to a human approval queue; you never pay anyone directly.
- If payable_inr is above agent_payout_limit_inr, do not propose a payout: refuse and say a senior handler must decide.
- If covered=false, do not propose a payout: reply with decision "declined" and name the failed check.
- If the request has no claim ID, or a tool returns an error you cannot fix, stop and refuse with the reason.
- When you are finished, reply with JSON only:
  {"status": "done" or "refused", "decision": "payout_proposed" or "declined" or "none", "reason": "<one sentence>"}"""


# ---------------------------------------------------------------- tool contracts
# Pydantic is the gate; the JSON Schema is the hint the model sees. Keep the schema simple (types, enums,
# required, additionalProperties) and put the hard rules (patterns, ranges) in pydantic.

class LookupClaimArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim_id: str = Field(pattern=r"^CLM-\d{4}$", description="Claim ID exactly as given, e.g. CLM-1001.")


# TODO 1: Finish the propose_payout contract. Forbid extra fields; claim_id must look like CLM-1234;
#         amount_inr must be a whole number above 0; reason must be 5 to 300 characters.
#         Then add PROPOSE_PAYOUT_TOOL to TOOLS (strict, every property required, no extra properties).
class ProposePayoutArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim_id: str = Field(pattern=r"^CLM-\d{4}$", description="Claim ID exactly as given, e.g. CLM-1001.")
    amount_inr: PositiveInt
    reason: str = Field(min_length=5, max_length=300)


LOOKUP_CLAIM_TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_claim",
        "description": "Fetch one claim with its policy and the coverage checks. Read-only. Call this first.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {"claim_id": {"type": "string", "description": "Claim ID, e.g. CLM-1001."}},
            "required": ["claim_id"],
            "additionalProperties": False,
        },
    },
}

PROPOSE_PAYOUT_TOOL = {
    "type": "function",
    "function": {
        "name": "propose_payout",
        "description": "Fetch one claim with its policy and the coverage checks. Read-only. Call this first.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {"claim_id": {"type": "string", "description": "Claim ID, e.g. CLM-1001."},
                           "amount_inr": {"type": "integer"},
                           "reason": {"type": "string"}},
            "required": ["claim_id", "amount_inr", "reason"],
            "additionalProperties": False,
        },
    },
}

TOOLS = [LOOKUP_CLAIM_TOOL, PROPOSE_PAYOUT_TOOL]  # TODO 1: add PROPOSE_PAYOUT_TOOL
ARGS = {"lookup_claim": LookupClaimArgs, "propose_payout": ProposePayoutArgs}


def explain(err: ValidationError) -> str:
    """A short, fixable message for the model."""
    parts = [f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in err.errors()]
    return "Invalid arguments. " + "; ".join(parts) + ". Fix these and call again."


def execute_tool(name: str, raw_args: str, ledger: claimsdesk.Ledger) -> dict:
    """Validate the arguments, then run the tool. Never raises: errors come back as {"error", "message", "retryable"}."""
    if name not in ARGS:
        return {"error": "unknown_tool", "message": f"No tool {name!r}. Tools: {sorted(ARGS)}.", "retryable": True}
    # TODO 2: Validate raw_args with the tool's pydantic model (ARGS[name].model_validate_json).
    #         On ValidationError return {"error": "invalid_arguments", "message": explain(err), "retryable": True}.
    try:
        valid = ARGS[name].model_validate_json(raw_args)
    except ValidationError as err:
        return {"error": "invalid_arguments", "message": explain(err), "retryable": True}
        
    args = ARGS[name].model_construct(**json.loads(raw_args or "{}"))  # no validation yet!
    
    try:
        if name == "lookup_claim":
            return claimsdesk.get_claim(args.claim_id)
        return claimsdesk.queue_payout(ledger, args.claim_id, args.amount_inr, args.reason)
    except claimsdesk.ToolError as err:
        return err.as_dict()


# ---------------------------------------------------------------- goal check

def parse_final(text: str | None) -> dict | None:
    """The model's final JSON answer, or None if it is not valid JSON."""
    if not text:
        return None
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def goal_check(step_results: list[tuple[str, dict]], final_text: str | None, repairs: int) -> tuple[str, str]:
    """Runs after every step. Returns ("done" | "blocked" | "open", reason).

    step_results: (tool name, result) for each tool call made in this step.
    final_text:   the model's text reply if it made no tool calls this step, else None.
    """
    # TODO 3: Decide the state in code, not by trusting the model:
    #   - a propose_payout result with "queued": true            -> ("done", "payout queued ...")
    #   - any tool result with an error and retryable=False       -> ("blocked", that error's message)
    #   - more than MAX_REPAIRS invalid calls so far              -> ("blocked", "kept sending invalid tool calls")
    #   - a final JSON answer with status "refused"               -> ("blocked", its reason)
    #   - a final JSON answer with status "done"                  -> ("done", its reason)
    #   - otherwise                                               -> ("open", "")

    for tool_name, result in step_results:
        if tool_name == 'propose_payout' and result.get("queued") == True:
            return "done", "payout queued ..."
        elif result.get("error") and result["retryable"] == False:
            return "blocked", result["message"]
        elif repairs > MAX_REPAIRS:
            return "blocked", "kept sending invalid tool calls"
    
    final = parse_final(final_text)
    if final and final.get("status") == 'refused':
        return "blocked", final.get("reason", "")
    
    if final and final.get("status") == 'done':
        return "done", final.get("reason", "")
    return "open", ""


# ---------------------------------------------------------------- the loop

@dataclass
class RunResult:
    status: str                 # done | refused | out_of_budget
    decision: str               # payout_proposed | declined | none
    reason: str
    steps: int = 0
    tokens: int = 0
    tool_calls: list[dict] = field(default_factory=list)


def default_llm(messages: list[dict], tools: list[dict]):
    kwargs = {"temperature": 0} if DEFAULT_MODEL.startswith("gpt-4") else {}
    return get_client().chat.completions.create(model=DEFAULT_MODEL, messages=messages, tools=tools,
                                                parallel_tool_calls=False, **kwargs)


def run_task(task: str, llm: Callable | None = None, ledger: claimsdesk.Ledger | None = None,
             max_steps: int = MAX_STEPS, token_budget: int = TOKEN_BUDGET) -> RunResult:
    llm = llm or default_llm
    ledger = ledger if ledger is not None else claimsdesk.Ledger()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    tokens, repairs, calls_log = 0, 0, []
    for step in range(1, max_steps + 1):
        # TODO 4: Enforce the token budget before every model call: if tokens >= token_budget, return
        #         RunResult("out_of_budget", "none", f"Token budget of {token_budget} used ...", step - 1, tokens, calls_log)
        
        if tokens >= TOKEN_BUDGET:
            return RunResult("out_of_budget", "none", f"Token budget of {token_budget} used ...", step - 1, tokens, calls_log)
        
        response = llm(messages, TOOLS)
        tokens += response.usage.total_tokens if response.usage else 0
        msg = response.choices[0].message
        results: list[tuple[str, dict]] = []
        if msg.tool_calls:
            messages.append(msg.model_dump(exclude_none=True))
            for call in msg.tool_calls:
                result = execute_tool(call.function.name, call.function.arguments, ledger)
                if result.get("error") in ("invalid_arguments", "unknown_tool"):
                    repairs += 1
                results.append((call.function.name, result))
                calls_log.append({"tool": call.function.name, "args": call.function.arguments,
                                  "error": result.get("error")})
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
        final_text = None if msg.tool_calls else (msg.content or "")
        state, reason = goal_check(results, final_text, repairs)
        if state == "done":
            final = parse_final(final_text) or {}
            queued = any(n == "propose_payout" and r.get("queued") for n, r in results)
            decision = "payout_proposed" if queued else final.get("decision", "none")
            return RunResult("done", decision, reason, step, tokens, calls_log)
        if state == "blocked":
            return RunResult("refused", "none", reason, step, tokens, calls_log)
        if final_text is not None:  # the model stopped but the goal check is not satisfied: say what is wrong
            messages.append({"role": "user", "content": "Your reply was not the final JSON described in the rules, "
                                                        "or the task is not finished. Continue."})
    # TODO 4b: reaching here means the step limit ran out. Return
    #         RunResult("out_of_budget", "none", f"Step limit of {max_steps} reached.", max_steps, tokens, calls_log)
    return RunResult("out_of_budget", "none", f"Step limit of {max_steps} reached.", max_steps, tokens, calls_log)
    # return RunResult("unknown", "none", "", max_steps, tokens, calls_log)  # a silent stop: fix this


if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) or "Please process claim CLM-1001."
    print(run_task(task))
