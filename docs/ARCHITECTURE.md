# Architecture

```
static/index.html     dashboard: scenarios, dataset arms, ablation, audit
app/server.py         stdlib HTTP server, JSON API, input validation, lock
app/engine.py         PaymentEvent, RecoveryAgent (proposes, cannot execute),
                      GuardrailVerifier (15 checks, ablation switch),
                      ModelRouter (simulated tiers), AuditTrail
                      (hash-chained, tamper-evident, JSONL export),
                      RecoveryService, seeded scenarios
app/evaluation.py     labelled synthetic dataset, fault injection,
                      six arms, check ablation, sensitivity sweep
tests/                24 unittest cases, stdlib only
```

Data flow: event -> ModelRouter picks tier (compressed routine, large
on escalation) -> RecoveryAgent proposes -> GuardrailVerifier checks
independently -> PASS executes (simulated), BLOCK stops, ESCALATE goes
to human review -> every decision appended to the hash-chained audit.

Trust boundary: the agent has no execution path. Only a PASS verdict
executes, and the verifier re-derives every safety fact from the event
and proposal rather than trusting the agent's rationale.

Production gaps, stated plainly: real status reconciliation with
issuers/gateways, issuer-code mapping, consent record storage,
idempotency persistence, measured model evaluation, auth, and rate
limiting are all out of scope for this synthetic prototype.
