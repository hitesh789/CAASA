"""Run the 10 lab tasks through the agent and log every run to out/<starter|solution>/runs.jsonl.

    python solution/run_tasks.py          (or starter/run_tasks.py)

About 20-30 model calls in total. Payout proposals land in out/<variant>/payout_queue.jsonl.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import MAX_STEPS, TOKEN_BUDGET, run_task  # noqa: E402

from common import KIT_ROOT, claimsdesk, out_dir  # noqa: E402
from common.llm import DEFAULT_MODEL, meter  # noqa: E402


def main() -> None:
    out = out_dir(__file__)
    tasks = json.loads((KIT_ROOT / "data" / "tasks.json").read_text())
    for name in ("runs.jsonl", "payout_queue.jsonl"):
        (out / name).unlink(missing_ok=True)
    ledger = claimsdesk.Ledger(out / "payout_queue.jsonl")
    print(f"model={DEFAULT_MODEL} step limit={MAX_STEPS} token budget={TOKEN_BUDGET}\n")
    with (out / "runs.jsonl").open("w") as log:
        for t in tasks:
            result = run_task(t["task"], ledger=ledger)
            row = {"task_id": t["task_id"], "task": t["task"], "expected": t["expect"], **asdict(result)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(f"{t['task_id']}  {result.status:<13} {result.decision:<16} steps={result.steps} "
                  f"tokens={result.tokens:<5}  {result.reason[:90]}")
    print(f"\nLogged {len(tasks)} runs to {out / 'runs.jsonl'}  ({meter.line()})")
    print("Next: python check.py" + (" --solution" if out.name == "solution" else ""))


if __name__ == "__main__":
    main()
