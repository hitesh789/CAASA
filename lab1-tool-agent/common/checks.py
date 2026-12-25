"""Tiny check runner used by every kit's check.py, plus a scripted stand-in model for offline tests.

    from common.checks import Checks
    c = Checks("Lab 1")            # reads --solution from argv; puts starter/ or solution/ on sys.path
    @c.check("Tool arguments are validated", hint="TODO 2 in agent.py")
    def _():
        assert ..., "what went wrong"
    c.finish()                      # prints a summary, exits 1 if anything failed
"""
from __future__ import annotations

import json
import sys
import traceback
import uuid
from pathlib import Path

KIT_ROOT = Path(__file__).resolve().parents[1]


class Checks:
    def __init__(self, title: str):
        self.title = title
        self.variant = "solution" if "--solution" in sys.argv else "starter"
        self.dir = KIT_ROOT / self.variant
        self.out = KIT_ROOT / "out" / self.variant
        if not self.dir.exists():
            raise SystemExit(f"No {self.variant}/ folder here. Run: python check.py" +
                             ("" if self.variant == "solution" else " --solution"))
        sys.path.insert(0, str(KIT_ROOT))
        sys.path.insert(0, str(self.dir))
        self.results: list[tuple[str, bool, str]] = []
        print(f"{title}: checking {self.variant}/\n")

    def check(self, name: str, hint: str = ""):
        def deco(fn):
            try:
                note = fn()
                self.results.append((name, True, note or ""))
                print(f"  PASS  {name}" + (f"  ({note})" if note else ""))
            except AssertionError as err:
                self.results.append((name, False, str(err)))
                print(f"  FAIL  {name}\n        {err}" + (f"\n        hint: {hint}" if hint else ""))
            except NotImplementedError as err:
                self.results.append((name, False, "not implemented"))
                print(f"  TODO  {name}: {err or 'not implemented yet'}" + (f"\n        hint: {hint}" if hint else ""))
            except Exception as err:  # a crash in learner code is a failed check, not a crashed checker
                self.results.append((name, False, repr(err)))
                tb = traceback.format_exception_only(type(err), err)[-1].strip()
                print(f"  FAIL  {name}\n        error: {tb}" + (f"\n        hint: {hint}" if hint else ""))
            return fn
        return deco

    def finish(self) -> None:
        failed = [r for r in self.results if not r[1]]
        print(f"\n{len(self.results) - len(failed)}/{len(self.results)} checks passed.")
        if failed:
            print("Not done yet: fix the FAIL/TODO lines above and run this again.")
            sys.exit(1)
        print("All done-when criteria met.")
        sys.exit(0)


def read_jsonl(path: Path) -> list[dict]:
    assert path.exists(), f"{path.relative_to(KIT_ROOT)} not found: run the lab script first"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def completion(content: str | None = None, tool_calls: list[tuple[str, dict]] | None = None, tokens: int = 100):
    """A ChatCompletion object like the API returns, for scripted offline tests."""
    from openai.types.chat import ChatCompletion

    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:8], "type": "function",
                              "function": {"name": n, "arguments": json.dumps(a)}} for n, a in tool_calls]
    return ChatCompletion.model_validate({
        "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "scripted",
        "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": tokens - 10, "completion_tokens": 10, "total_tokens": tokens},
    })
