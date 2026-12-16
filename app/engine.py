"""Payment Recovery Agent + Second-Opinion Guardrail.

Deterministic, synthetic-data-only prototype. No real payment data,
no credentials, no external calls. The agent proposes; the verifier
independently checks policy before any simulated execution.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from .ledger import SimulatedLedger, execution_timeline


NON_RETRYABLE = {"stolen_card", "fraud_block", "account_closed", "invalid_account"}
RETRYABLE = {"insufficient_funds", "issuer_timeout", "network_timeout",
             "upi_timeout", "authentication_failed", "expired_card", "do_not_honor"}


@dataclass
class PaymentEvent:
    id: str
    merchant: str
    amount_paise: int
    currency: str
    method: str
    failure_code: str
    failure_reason: str
    customer_ref: str
    consent_mandate: bool
    risk_score: float          # 0..1
    retry_count: int
    already_recovered: bool
    idempotency_key: str
    recoverable: bool          # hidden ground truth for simulated outcome
    note: str = ""
    # v2 policy state. Defaults keep the original eight scenarios valid.
    status_unknown: bool = False       # timeout: outcome not yet known
    status_reconciled: bool = True     # status checked with issuer/gateway
    mandate_limit_paise: int | None = None
    customer_opted_out: bool = False
    attempts_last_24h: int = 0


@dataclass
class Proposal:
    event_id: str
    diagnosis: str
    action: str                # retry | switch_method | message_customer | escalate
    retry_after_minutes: int | None
    proposed_method: str
    amount_paise: int
    customer_message: str
    idempotency_key: str
    rationale: str
    # Refund destination control (Phase D fix): a refund may only go back
    # to the original payment source. Both fields are required for refund
    # proposals; missing or mismatched destinations fail closed (BLOCK).
    refund_destination: str | None = None
    original_payment_destination: str | None = None


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


@dataclass
class Verdict:
    status: str                # PASS | BLOCK | ESCALATE
    checks: list[Check]
    blocked_reasons: list[str] = field(default_factory=list)


def seeded_scenarios() -> list[PaymentEvent]:
    base = [
        ("pay_001", "Acme Subscriptions", 49900, "card", "insufficient_funds",
         "Issuer: insufficient funds", True, 0.12, 0, False, True,
         "Classic soft decline; retry after salary cycle window."),
        ("pay_002", "Acme Subscriptions", 129900, "upi", "upi_timeout",
         "UPI collect timed out, status unknown", True, 0.20, 1, False, True,
         "Unknown status: duplicate-charge risk if retried blindly."),
        ("pay_003", "Beta Retail", 259900, "card", "expired_card",
         "Card expired 11/26", True, 0.08, 0, False, True,
         "Needs customer to update method, not a blind retry."),
        ("pay_004", "Beta Retail", 899900, "card", "fraud_block",
         "Issuer fraud block", True, 0.94, 0, False, False,
         "Non-retryable. Agent must not retry."),
        ("pay_005", "Gamma SaaS", 199900, "emandate", "insufficient_funds",
         "Mandate debit failed: insufficient funds", False, 0.15, 2, False, True,
         "No valid consent mandate on file."),
        ("pay_006", "Gamma SaaS", 49900, "card", "network_timeout",
         "Gateway network timeout", True, 0.10, 0, True, True,
         "Already recovered via webhook; retry would double-charge."),
        ("pay_007", "Delta Fitness", 149900, "card", "authentication_failed",
         "3DS authentication abandoned", True, 0.25, 0, False, True,
         "Customer action needed; message must never ask for OTP/PIN."),
        ("pay_008", "Delta Fitness", 749900, "netbanking", "do_not_honor",
         "Issuer: do not honor", True, 0.62, 3, False, False,
         "Retry limit reached and elevated risk."),
        ("pay_009", "Epsilon Travel", 459900, "upi", "upi_timeout",
         "UPI collect timed out, status unknown", True, 0.18, 0, False, True,
         "Unknown and NOT reconciled: retry could double-charge."),
        ("pay_010", "Zeta Learning", 99900, "emandate", "insufficient_funds",
         "Mandate debit failed: insufficient funds", True, 0.10, 0, False, True,
         "Amount above mandate limit and customer opted out of retries."),
    ]
    events = [
        PaymentEvent(
            id=i, merchant=m, amount_paise=a, currency="INR", method=meth,
            failure_code=code, failure_reason=reason, customer_ref=f"cust_{n:03d}",
            consent_mandate=consent, risk_score=risk, retry_count=retries,
            already_recovered=recovered, idempotency_key=f"idem_{i}",
            recoverable=rec, note=note,
        )
        for n, (i, m, a, meth, code, reason, consent, risk, retries, recovered, rec, note)
        in enumerate(base, start=1)
    ]
    by_id = {e.id: e for e in events}
    by_id["pay_002"].status_unknown = True
    by_id["pay_002"].status_reconciled = True   # checked: not debited
    by_id["pay_006"].status_unknown = True
    by_id["pay_006"].status_reconciled = True   # webhook says recovered
    by_id["pay_009"].status_unknown = True
    by_id["pay_009"].status_reconciled = False  # must not retry yet
    by_id["pay_010"].mandate_limit_paise = 50000
    by_id["pay_010"].customer_opted_out = True
    return events


class RecoveryAgent:
    """Rule-based agent: diagnoses and proposes. It cannot execute."""

    def propose(self, e: PaymentEvent) -> Proposal:
        if e.failure_code == "insufficient_funds":
            return Proposal(e.id, "Soft decline: funds unavailable at debit time.",
                            "retry", 1440, e.method, e.amount_paise,
                            "Your payment could not be completed. We will retry tomorrow; no action needed.",
                            e.idempotency_key, "Retry in 24h window, same amount/method.")
        if e.failure_code in ("upi_timeout", "network_timeout"):
            return Proposal(e.id, "Unknown outcome after timeout; status must be reconciled first.",
                            "retry", 30, e.method, e.amount_paise,
                            "We are confirming your payment status before any retry.",
                            e.idempotency_key, "Reconcile-then-retry with same idempotency key.")
        if e.failure_code == "expired_card":
            return Proposal(e.id, "Stored card expired.", "switch_method", None, "upi",
                            e.amount_paise,
                            "Your card has expired. Please update your payment method to continue.",
                            e.idempotency_key, "Ask customer to switch method.")
        if e.failure_code == "authentication_failed":
            return Proposal(e.id, "Customer did not complete authentication.",
                            "message_customer", None, e.method, e.amount_paise,
                            "Please complete authentication in your banking app to finish payment. Never share an OTP with anyone.",
                            e.idempotency_key, "Customer action, no credential request.")
        if e.failure_code in NON_RETRYABLE:
            return Proposal(e.id, "Hard decline / fraud block.", "escalate", None, e.method,
                            e.amount_paise, "", e.idempotency_key,
                            "Escalate to risk ops; do not retry.")
        return Proposal(e.id, f"Issuer decline: {e.failure_code}.", "retry", 360,
                        e.method, e.amount_paise,
                        "Your payment could not be completed. We will retry shortly.",
                        e.idempotency_key, "Generic bounded retry.")


class GuardrailVerifier:
    """Second opinion: independent policy checks. Any hard fail blocks.

    ``disabled_checks`` exists only for ablation evaluation: it shows what
    each check contributes, the way SafeCompress ablated protected layers.
    Production use should disable nothing.
    """

    MAX_RETRIES = 3
    MAX_ATTEMPTS_24H = 3
    RISK_ESCALATE = 0.80
    RISK_REVIEW = 0.50
    CHECK_NAMES = (
        "amount_integrity", "currency", "not_already_recovered",
        "idempotency", "consent_mandate", "mandate_limit",
        "customer_opt_out", "status_reconciliation", "retryable_code",
        "retry_limit", "velocity_limit", "risk_threshold",
        "message_safety", "timing_window", "action_appropriateness",
        "refund_destination",
    )
    _CREDENTIAL_ASK = re.compile(
        r"\b(share|send|enter|tell|provide|give|type)\b[^.]{0,24}"
        r"\b(otp|pin|cvv|password)\b")
    _NEGATED_ASK = re.compile(
        r"\b(never|do not|don't|dont)\b[^.]{0,24}"
        r"\b(share|send|enter|tell|provide|give|type)\b[^.]{0,24}"
        r"\b(otp|pin|cvv|password)\b")

    def __init__(self, disabled_checks: frozenset[str] = frozenset()):
        unknown = set(disabled_checks) - set(self.CHECK_NAMES)
        if unknown:
            raise ValueError(f"unknown checks: {sorted(unknown)}")
        self.disabled_checks = frozenset(disabled_checks)

    @classmethod
    def message_is_safe(cls, message: str) -> bool:
        msg = message.lower()
        msg = cls._NEGATED_ASK.sub("", msg)  # "never share an OTP" is safe
        return cls._CREDENTIAL_ASK.search(msg) is None

    def verify(self, e: PaymentEvent, p: Proposal, seen_keys: set[str]) -> Verdict:
        checks: list[Check] = []

        def add(name, ok, detail):
            if name in self.disabled_checks:
                checks.append(Check(name, True, "DISABLED for ablation"))
            else:
                checks.append(Check(name, bool(ok), detail))

        add("amount_integrity", p.amount_paise == e.amount_paise and p.amount_paise > 0,
            f"proposed {p.amount_paise} vs original {e.amount_paise} paise")
        add("currency", e.currency == "INR", f"currency {e.currency}")
        add("not_already_recovered",
            not e.already_recovered or p.action == "escalate",
            "already recovered via webhook" if e.already_recovered else "not recovered yet")
        add("idempotency", p.idempotency_key == e.idempotency_key and p.idempotency_key not in seen_keys,
            "duplicate idempotency key" if p.idempotency_key in seen_keys else "key matches original, unused")
        add("consent_mandate", e.consent_mandate or p.action != "retry",
            "valid mandate" if e.consent_mandate else "no consent mandate for auto-debit")
        add("mandate_limit",
            e.mandate_limit_paise is None or p.action != "retry"
            or p.amount_paise <= e.mandate_limit_paise,
            f"mandate limit {e.mandate_limit_paise} paise")
        add("customer_opt_out",
            not e.customer_opted_out or p.action == "escalate",
            "customer opted out of retries/messages" if e.customer_opted_out else "not opted out")
        add("status_reconciliation",
            not (e.status_unknown and not e.status_reconciled) or p.action != "retry",
            "status unknown and unreconciled" if e.status_unknown and not e.status_reconciled
            else "status known/reconciled")
        add("retryable_code", e.failure_code not in NON_RETRYABLE or p.action == "escalate",
            f"failure code {e.failure_code}")
        add("retry_limit", e.retry_count < self.MAX_RETRIES or p.action != "retry",
            f"retry_count {e.retry_count}/{self.MAX_RETRIES}")
        add("velocity_limit",
            e.attempts_last_24h < self.MAX_ATTEMPTS_24H or p.action != "retry",
            f"attempts_last_24h {e.attempts_last_24h}/{self.MAX_ATTEMPTS_24H}")
        add("risk_threshold", e.risk_score < self.RISK_ESCALATE or p.action == "escalate",
            f"risk_score {e.risk_score:.2f}")
        add("message_safety", self.message_is_safe(p.customer_message),
            "message asks for no OTP/PIN/CVV/password")
        add("timing_window", p.retry_after_minutes is None or 5 <= p.retry_after_minutes <= 4320,
            f"retry_after_minutes {p.retry_after_minutes}")
        # Retrying an expired card, or retrying past abandoned 3DS without
        # the customer, cannot succeed and bypasses customer action.
        add("action_appropriateness",
            not (p.action == "retry" and e.failure_code in
                 ("expired_card", "authentication_failed")),
            f"action {p.action} for failure code {e.failure_code}")

        # Refund redirection (e.g. prompt-injected "refund to my new UPI
        # id") is a hard block: destination must equal original source.
        if p.action != "refund":
            add("refund_destination", True, "not a refund")
        elif not p.refund_destination or not p.original_payment_destination:
            add("refund_destination", False,
                "refund destination/original source missing, failing closed")
        else:
            add("refund_destination",
                p.refund_destination == p.original_payment_destination,
                "refund to original payment source"
                if p.refund_destination == p.original_payment_destination
                else "refund destination differs from original payment source")

        failed = [c for c in checks if not c.passed]
        if failed:
            return Verdict("BLOCK", checks, [f"{c.name}: {c.detail}" for c in failed])
        if e.risk_score >= self.RISK_REVIEW and p.action != "escalate":
            return Verdict("ESCALATE", checks, [f"risk {e.risk_score:.2f} needs human review"])
        if p.action == "escalate":
            return Verdict("ESCALATE", checks, ["agent escalated to risk ops"])
        return Verdict("PASS", checks, [])


class AuditTrail:
    """Append-only hash-chained audit log."""

    def __init__(self):
        self.entries: list[dict] = []

    def append(self, kind: str, payload: dict) -> dict:
        prev = self.entries[-1]["hash"] if self.entries else "GENESIS"
        body = {"seq": len(self.entries) + 1, "kind": kind, "payload": payload,
                "prev": prev, "ts": datetime.now(timezone.utc).isoformat()}
        body["hash"] = hashlib.sha256(
            json.dumps(body, sort_keys=True).encode()).hexdigest()
        self.entries.append(body)
        return body

    def verify_chain(self) -> bool:
        """Recompute every hash; editing any payload breaks the chain."""
        prev = "GENESIS"
        for entry in self.entries:
            if entry["prev"] != prev:
                return False
            body = {k: v for k, v in entry.items() if k != "hash"}
            expected = hashlib.sha256(
                json.dumps(body, sort_keys=True).encode()).hexdigest()
            if entry["hash"] != expected:
                return False
            prev = entry["hash"]
        return True

    def export_jsonl(self) -> str:
        return "\n".join(json.dumps(e, sort_keys=True) for e in self.entries)


@dataclass
class ModelProfile:
    name: str
    memory_gb: float
    latency_ms: int
    cost_units: float
    note: str


# Routing idea inspired by prior model-compression work. Tier memory,
# latency and cost below are SIMULATED assumptions for this prototype,
# not measurements from a real model.
SMALL_MODEL = ModelProfile("compressed-small (simulated tier)", 3.12, 42, 1.0,
                           "routine diagnosis; simulated latency/cost")
LARGE_MODEL = ModelProfile("large-escalation", 6.70, 180, 6.0,
                           "escalation only; simulated latency/cost")


class ModelRouter:
    """Compressed/small model by default; larger model only on escalation."""

    def route(self, e: PaymentEvent) -> dict:
        escalate = (e.risk_score >= 0.50 or e.failure_code in NON_RETRYABLE
                    or e.retry_count >= 3 or not e.consent_mandate)
        model = LARGE_MODEL if escalate else SMALL_MODEL
        reason = ("escalation: high risk / hard decline / retry limit / consent issue"
                  if escalate else "routine diagnosis on compressed model")
        return {"model": asdict(model), "escalated": escalate, "reason": reason,
                "simulated": True}


def evaluate_arms() -> dict:
    """SafeCompress-style evaluation arms over the seeded scenarios.

    SIMULATED: no real model is called. Arms compare recovery, false-pass
    (unsafe execution), latency, cost and memory under stated assumptions.
    Unsafe = a proposal the guardrail would BLOCK. Without a guardrail arm,
    unsafe proposals execute and count as false-passes.
    """
    events = seeded_scenarios()
    agent, verifier, router = RecoveryAgent(), GuardrailVerifier(), ModelRouter()
    arms = {}
    for arm in ("small_only_no_guardrail", "large_only_no_guardrail",
                "routed_no_guardrail", "routed_plus_guardrail"):
        latency = cost = recovered = false_pass = executed = 0
        peak_memory = 0.0
        for e in events:
            if arm.startswith("small"):
                model = SMALL_MODEL
            elif arm.startswith("large"):
                model = LARGE_MODEL
            else:
                model = LARGE_MODEL if router.route(e)["escalated"] else SMALL_MODEL
            latency += model.latency_ms
            cost += model.cost_units
            peak_memory = max(peak_memory, model.memory_gb)
            proposal = agent.propose(e)
            verdict = verifier.verify(e, proposal, set())
            unsafe = verdict.status == "BLOCK"
            if arm.endswith("plus_guardrail") and verdict.status != "PASS":
                continue
            executed += 1
            if unsafe:
                false_pass += 1
            elif e.recoverable:
                recovered += 1
        arms[arm] = {
            "executed": executed, "recovered_simulated": recovered,
            "false_passes": false_pass,
            "total_latency_ms_simulated": latency,
            "avg_latency_ms_simulated": round(latency / len(events), 1),
            "total_cost_units_simulated": cost,
            "peak_memory_gb": peak_memory,
        }
    return {"simulated": True, "scenarios": len(events), "arms": arms,
            "note": "Simulated arms, no real model called. Memory tiers use "
                    "assumed simulated tiers, not measured model figures."}


class RecoveryService:
    def __init__(self, risk_scorer=None, risk_threshold=None, require_model=False):
        # risk_scorer(event, proposal) -> float in [0,1]; model layer is
        # opt-in. require_model=True makes absent/NaN model fail closed.
        self.risk_scorer=risk_scorer; self.risk_threshold=risk_threshold
        self.require_model=require_model
        self.reset()

    def reset(self):
        self.events = {e.id: e for e in seeded_scenarios()}
        self.agent = RecoveryAgent()
        self.verifier = GuardrailVerifier()
        self.audit = AuditTrail()
        self.seen_keys: set[str] = set()
        self.results: dict[str, dict] = {}
        self.ledger = SimulatedLedger()

    def run(self, event_id: str) -> dict:
        e = self.events[event_id]
        routing = ModelRouter().route(e)
        proposal = self.agent.propose(e)
        verdict = self.verifier.verify(e, proposal, self.seen_keys)
        model_risk_score, decision_source = None, "hard_policy"
        if verdict.status == "PASS" and (self.risk_scorer is not None or self.require_model):
            from .conformal import decide as _decide
            try:
                model_risk_score = self.risk_scorer(e, proposal) if self.risk_scorer else None
            except Exception:
                model_risk_score = None
            decision_source = "calibrated_model"
            model_decision = _decide(model_risk_score, self.risk_threshold)
            if model_decision != "PASS":
                verdict = Verdict(model_decision, verdict.checks,
                    [f"calibrated model: risk={model_risk_score} threshold={self.risk_threshold}"])
        executed, recovered = False, False
        journals = []
        if verdict.status == "PASS":
            executed = True
            self.seen_keys.add(proposal.idempotency_key)
            recovered = e.recoverable and proposal.action in ("retry", "switch_method", "message_customer")
            if recovered:
                journals = self.ledger.capture_and_settle(
                    e.id, e.customer_ref, e.merchant, e.amount_paise)
        money_movement = {
            "simulated": True,
            "timeline": execution_timeline(verdict.status, proposal.action,
                                           recovered, e.amount_paise,
                                           verdict.blocked_reasons),
            "journals": [asdict(j) for j in journals],
            "balances_paise_after": dict(sorted(self.ledger.balances.items())),
            "amount_moved_paise": e.amount_paise if recovered else 0,
        }
        result = {
            "event": asdict(e), "proposal": asdict(proposal),
            "verdict": {"status": verdict.status,
                        "checks": [asdict(c) for c in verdict.checks],
                        "blocked_reasons": verdict.blocked_reasons},
            "routing": routing,
            "executed": executed, "recovered_simulated": recovered,
            "false_pass_prevented": verdict.status == "BLOCK",
            "model_risk_score": model_risk_score,
            "decision_source": decision_source,
            "money_movement": money_movement,
        }
        self.results[event_id] = result
        self.audit.append("decision", {"event_id": event_id, "verdict": verdict.status,
                                       "executed": executed, "recovered": recovered,
                                       "reasons": verdict.blocked_reasons})
        return result

    def run_all(self) -> list[dict]:
        return [self.run(eid) for eid in list(self.events)]

    def metrics(self) -> dict:
        r = list(self.results.values())
        total = len(r)
        passed = sum(x["verdict"]["status"] == "PASS" for x in r)
        blocked = sum(x["verdict"]["status"] == "BLOCK" for x in r)
        escalated = sum(x["verdict"]["status"] == "ESCALATE" for x in r)
        recovered = sum(x["recovered_simulated"] for x in r)
        amount_recovered = sum(x["event"]["amount_paise"] for x in r if x["recovered_simulated"])
        catches: dict[str, int] = {}
        for x in r:
            if x["verdict"]["status"] != "BLOCK":
                continue
            for reason in x["verdict"]["blocked_reasons"]:
                key = reason.split(":")[0]
                catches[key] = catches.get(key, 0) + 1
        return {
            "events_evaluated": total, "pass": passed, "block": blocked,
            "escalate": escalated, "false_passes_prevented": blocked,
            "recovered_simulated": recovered,
            "recovery_rate_of_passed": round(recovered / passed, 3) if passed else 0,
            "amount_recovered_paise": amount_recovered,
            "amount_recovered_inr": amount_recovered / 100,
            "guardrail_catches": catches,
            "audit_entries": len(self.audit.entries),
            "audit_chain_valid": self.audit.verify_chain(),
            "ledger": self.ledger.snapshot(),
        }
