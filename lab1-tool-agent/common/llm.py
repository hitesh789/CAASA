"""One way to reach the model from every lab, with a meter that counts calls and tokens.

The ADaSci GenAI sandbox already sets OPENAI_API_KEY and OPENAI_BASE_URL (a capped, OpenAI-compatible
relay: 300 calls and 400k tokens per 60-minute session, no streaming). Every HTTP call to the model goes
through MeteredTransport below, whichever library makes it (openai, LangChain, the OpenAI Agents SDK),
so the counts you see are the counts the relay sees.
"""
from __future__ import annotations

import atexit
import json
import os
import sys
import threading
from pathlib import Path

import httpx2
from openai import AsyncOpenAI, OpenAI

KIT_ROOT = Path(__file__).resolve().parents[1]
USAGE_FILE = KIT_ROOT / "out" / "usage.jsonl"

DEFAULT_MODEL = os.environ.get("MODEL", "gpt-4.1-mini")
CHEAP_MODEL = os.environ.get("CHEAP_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-3-small")
ALLOWED_MODELS = {"gpt-5.4-mini", "gpt-5.4-nano", "gpt-4.1-mini", "gpt-4o-mini", "text-embedding-3-small"}

SESSION_CALLS, SESSION_TOKENS = 300, 400_000  # what the sandbox relay allows per session
MAX_CALLS = int(os.environ.get("LAB_MAX_CALLS", 150))  # this process stops itself here
MAX_TOKENS = int(os.environ.get("LAB_MAX_TOKENS", 250_000))
QUIET = os.environ.get("LAB_QUIET") == "1"

# USD per 1M tokens: (input, cached input, output). Example list prices; check your provider's price page
# and edit these before you quote a cost. Unknown prices are None and cost_usd() refuses to guess.
PRICES_USD_PER_1M: dict[str, tuple[float, float, float] | None] = {
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-5.4-mini": None,
    "gpt-5.4-nano": None,
    "text-embedding-3-small": (0.02, 0.02, 0.0),
}

_LLM_PATHS = ("/chat/completions", "/responses", "/embeddings")


class Meter:
    """Counts model calls and tokens for this process, by model."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.calls = 0
        self.by_model: dict[str, dict[str, int]] = {}

    @property
    def tokens(self) -> int:
        return sum(m["input"] + m["output"] for m in self.by_model.values())

    def over_budget(self) -> str | None:
        if self.calls >= MAX_CALLS:
            return f"this run reached LAB_MAX_CALLS={MAX_CALLS}"
        if self.tokens >= MAX_TOKENS:
            return f"this run reached LAB_MAX_TOKENS={MAX_TOKENS}"
        return None

    def record(self, model: str, usage: dict) -> None:
        inp = usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
        out = usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        cached = details.get("cached_tokens", 0) or 0
        with self.lock:
            self.calls += 1
            m = self.by_model.setdefault(model, {"calls": 0, "input": 0, "cached": 0, "output": 0})
            m["calls"] += 1
            m["input"] += inp
            m["cached"] += cached
            m["output"] += out
        if not QUIET:
            print(f"    [llm] {self.line()}", file=sys.stderr)

    def line(self) -> str:
        return f"calls {self.calls} · tokens {self.tokens:,} (session cap {SESSION_CALLS} calls / {SESSION_TOKENS:,} tokens)"

    def snapshot(self) -> dict:
        with self.lock:
            return {"calls": self.calls, "tokens": self.tokens,
                    "by_model": json.loads(json.dumps(self.by_model))}


meter = Meter()


def cost_usd(by_model: dict[str, dict[str, int]]) -> float:
    """Cost of a usage snapshot's by_model dict, from PRICES_USD_PER_1M."""
    total = 0.0
    for model, m in by_model.items():
        price = PRICES_USD_PER_1M.get(model)
        if price is None:
            raise ValueError(f"No price for {model}: add it to PRICES_USD_PER_1M in common/llm.py")
        p_in, p_cached, p_out = price
        total += ((m["input"] - m["cached"]) * p_in + m["cached"] * p_cached + m["output"] * p_out) / 1e6
    return total


def diff(after: dict, before: dict) -> dict:
    """Usage between two snapshots (for cost per task)."""
    out = {}
    for model, m in after["by_model"].items():
        b = before["by_model"].get(model, {"calls": 0, "input": 0, "cached": 0, "output": 0})
        d = {k: m[k] - b[k] for k in m}
        if d["calls"]:
            out[model] = d
    return {"calls": after["calls"] - before["calls"], "tokens": after["tokens"] - before["tokens"], "by_model": out}


def _budget_response(request, why: str):
    body = {"error": {"message": f"Lab budget stop: {why}. Raise it with the env var, or start a new session.",
                      "type": "lab_budget", "code": "lab_budget"}}
    return httpx2.Response(429, headers={"x-should-retry": "false"}, json=body, request=request)


def _after(request, response):
    if response.status_code != 200:
        return response
    try:
        body = json.loads(response.content)
        model = json.loads(request.content or b"{}").get("model", "?")
    except ValueError:
        return response
    meter.record(model, body.get("usage") or {})  # the model we asked for, so prices match
    return response


def _rebuild(request, response, content: bytes):
    headers = [(k, v) for k, v in response.headers.items() if k.lower() not in ("content-encoding", "content-length")]
    return httpx2.Response(response.status_code, headers=headers, content=content,
                           request=request, extensions=response.extensions)


class MeteredTransport(httpx2.HTTPTransport):
    def handle_request(self, request):
        if not request.url.path.endswith(_LLM_PATHS):
            return super().handle_request(request)
        why = meter.over_budget()
        if why:
            return _budget_response(request, why)
        response = super().handle_request(request)
        content = response.read()
        return _after(request, _rebuild(request, response, content))


class AsyncMeteredTransport(httpx2.AsyncHTTPTransport):
    async def handle_async_request(self, request):
        if not request.url.path.endswith(_LLM_PATHS):
            return await super().handle_async_request(request)
        why = meter.over_budget()
        if why:
            return _budget_response(request, why)
        response = await super().handle_async_request(request)
        content = await response.aread()
        return _after(request, _rebuild(request, response, content))


def _env() -> tuple[str, str | None]:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("OPENAI_API_KEY is not set. In the ADaSci GenAI sandbox it is set for you; "
                         "elsewhere export OPENAI_API_KEY and OPENAI_BASE_URL first.")
    return key, os.environ.get("OPENAI_BASE_URL")


def http_client() -> httpx2.Client:
    return httpx2.Client(transport=MeteredTransport(), timeout=httpx2.Timeout(90.0, connect=10.0))


def async_http_client() -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=AsyncMeteredTransport(), timeout=httpx2.Timeout(90.0, connect=10.0))


def get_client() -> OpenAI:
    key, base = _env()
    return OpenAI(api_key=key, base_url=base, http_client=http_client(), max_retries=2)


def get_async_client() -> AsyncOpenAI:
    key, base = _env()
    return AsyncOpenAI(api_key=key, base_url=base, http_client=async_http_client(), max_retries=2)


def _save_usage() -> None:
    snap = meter.snapshot()
    if not snap["calls"]:
        return
    USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with USAGE_FILE.open("a") as f:
        f.write(json.dumps({"script": Path(sys.argv[0]).name, **snap}) + "\n")
    if not QUIET:
        total = kit_total()
        print(f"[llm] this run: {snap['calls']} calls, {snap['tokens']:,} tokens · all runs of this kit so far: "
              f"{total['calls']} calls, {total['tokens']:,} tokens (out/usage.jsonl)", file=sys.stderr)


def kit_total() -> dict:
    calls = tokens = 0
    if USAGE_FILE.exists():
        for line in USAGE_FILE.read_text().splitlines():
            row = json.loads(line)
            calls += row["calls"]
            tokens += row["tokens"]
    return {"calls": calls, "tokens": tokens}


atexit.register(_save_usage)
