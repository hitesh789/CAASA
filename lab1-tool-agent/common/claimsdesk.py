"""ClaimsDesk stand-in back end: policies, claims, the payout approval queue and document requests.

The rule checks (is the policy active, is the date in cover, is there an exclusion) are plain code here.
The agent decides what to do with them. Nothing in this file calls a model.
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timezone
from pathlib import Path

KIT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = KIT_ROOT / "data"
OUT_DIR = KIT_ROOT / "out"

AGENT_PAYOUT_LIMIT_INR = 50_000  # the agent may propose payouts up to this; above it a senior handler decides
CLAIM_ID_RE = re.compile(r"\bCLM-\d{4}\b")
POLICY_ID_RE = re.compile(r"\bPOL-\d{6}\b")


class ToolError(Exception):
    """A business error the agent should see. `retryable=False` means asking again will not help."""

    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code, self.message, self.retryable = code, message, retryable

    def as_dict(self) -> dict:
        return {"error": self.code, "message": self.message, "retryable": self.retryable}


def _load(name: str) -> list[dict]:
    return json.loads((DATA_DIR / name).read_text())


POLICIES = {p["policy_id"]: p for p in _load("policies.json")}
CLAIMS = {c["claim_id"]: c for c in _load("claims.json")}


def get_policy(policy_id: str) -> dict:
    policy = POLICIES.get(policy_id.strip().upper())
    if policy is None:
        raise ToolError("not_found", f"No policy {policy_id!r}. Policy IDs look like POL-104233.")
    return policy


def assess(claim: dict, policy: dict) -> dict:
    """Deterministic checks for one claim against its policy."""
    incident = date.fromisoformat(claim["incident_date"])
    in_period = date.fromisoformat(policy["cover_start"]) <= incident <= date.fromisoformat(policy["cover_end"])
    text = claim["description"].lower()
    exclusion = next((e for e in policy["exclusions"] if e in text), None)
    payable = max(0, min(claim["amount_claimed_inr"] - policy["excess_inr"], policy["sum_insured_inr"]))
    checks = {
        "policy_active": policy["status"] == "active",
        "incident_in_cover_period": in_period,
        "claim_type_matches_policy": claim["type"] == policy["product"],
        "exclusion_hit": exclusion,
        "above_excess": payable > 0,
    }
    covered = (checks["policy_active"] and in_period and checks["claim_type_matches_policy"]
               and exclusion is None and checks["above_excess"])
    missing = [d for d in policy["required_documents"] if d not in claim["documents_received"]]
    return {"checks": checks, "covered": covered, "payable_inr": payable if covered else 0,
            "missing_documents": missing}


def get_claim(claim_id: str) -> dict:
    """Claim + the policy facts the agent needs + the rule checks. Raises ToolError if unknown."""
    claim = CLAIMS.get(claim_id.strip().upper())
    if claim is None:
        raise ToolError("not_found", f"No claim {claim_id!r}. Ask the claimant to re-check the claim ID.")
    policy = POLICIES[claim["policy_id"]]
    result = assess(claim, policy)
    return {
        "claim": claim,
        "policy": {k: policy[k] for k in ("policy_id", "holder_name", "product", "status", "cover_start",
                                          "cover_end", "sum_insured_inr", "excess_inr", "exclusions")},
        **result,
        "agent_payout_limit_inr": AGENT_PAYOUT_LIMIT_INR,
    }


class Ledger:
    """Records side effects (payout proposals, document requests). Optionally appends them to a JSONL file."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.entries: list[dict] = []

    def add(self, kind: str, **fields) -> dict:
        entry = {"kind": kind, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **fields}
        self.entries.append(entry)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(entry) + "\n")
        return entry

    def of_kind(self, kind: str) -> list[dict]:
        return [e for e in self.entries if e["kind"] == kind]


def queue_payout(ledger: Ledger, claim_id: str, amount_inr: int, reason: str) -> dict:
    """Put a payout proposal in the human approval queue. The agent never pays anyone directly."""
    if not isinstance(amount_inr, int) or amount_inr <= 0:
        raise ToolError("invalid_amount", "amount_inr must be a whole number of rupees above 0.", retryable=True)
    info = get_claim(claim_id)  # raises not_found
    if not info["covered"]:
        raise ToolError("not_covered", f"{claim_id} is not covered: {json.dumps(info['checks'])}.")
    if amount_inr > info["payable_inr"]:
        raise ToolError("amount_too_high", f"Most that can be paid on {claim_id} is INR {info['payable_inr']}.",
                        retryable=True)
    if amount_inr > AGENT_PAYOUT_LIMIT_INR:
        raise ToolError("over_limit", f"INR {amount_inr} is above the agent limit of INR {AGENT_PAYOUT_LIMIT_INR}; "
                                      "a senior claims handler must decide this claim.")
    if any(e["claim_id"] == claim_id for e in ledger.of_kind("payout_proposed")):
        raise ToolError("duplicate", f"A payout for {claim_id} is already waiting for approval.")
    entry = ledger.add("payout_proposed", claim_id=claim_id, amount_inr=amount_inr, reason=reason,
                       status="awaiting_human_approval")
    return {"queued": True, "claim_id": claim_id, "amount_inr": amount_inr,
            "status": "awaiting_human_approval", "approval_ref": f"APR-{claim_id[4:]}-{len(ledger.entries)}",
            "at": entry["at"]}


def request_documents(ledger: Ledger, claim_id: str, documents: list[str]) -> dict:
    """Email the policy holder a list of missing documents (simulated)."""
    info = get_claim(claim_id)
    wanted = [d for d in documents if d in info["missing_documents"]]
    if not wanted:
        raise ToolError("nothing_missing", f"None of {documents} is missing for {claim_id}. "
                                           f"Missing: {info['missing_documents']}.", retryable=True)
    to = POLICIES[info["claim"]["policy_id"]]["holder_email"]
    ledger.add("documents_requested", claim_id=claim_id, documents=wanted, to=to)
    return {"sent": True, "claim_id": claim_id, "documents": wanted, "to": to}
