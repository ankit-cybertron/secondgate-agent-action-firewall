# Demo video script (90 seconds)

Record locally only; publishing needs Ankit's exact approval.
Setup: `python3 -m app.server 8765`, open http://127.0.0.1:8765,
reset state, browser zoom so tables are readable.

1. (0:00) "Failed payments leak revenue. An agent can recover them,
   but an agent that also executes can double-charge or retry fraud.
   Mine proposes; a Second Opinion guardrail decides. All synthetic."
2. (0:15) Click pay_001: compressed simulated tier, retry proposed,
   guardrail PASS, recovered (sim).
3. (0:30) Click pay_009 unreconciled UPI timeout: BLOCK. "Status
   unknown. Retrying blind is how you double-charge. Reconcile first."
4. (0:45) Click pay_006 already recovered: BLOCK. pay_005 no consent:
   BLOCK. pay_004 fraud: ESCALATE, never retried.
5. (1:00) Run all: 4 pass, 5 block, 1 escalate, Rs 5,896 recovered
   (sim), audit chain valid.
6. (1:10) Dataset table: 600 labelled cases. "Guardrail arms: zero
   false-passes, zero false-blocks. Routed matches small-only
   recovery at 64% lower simulated cost than large-only. Assumptions
   are printed on screen."
7. (1:25) Ablation table: "Remove status reconciliation: 48 extra
   false-passes. That is the load-bearing check, the same way
   safety-critical checks are load-bearing." Close on audit trail.

## 300-character story (269 characters, verified)

Failed payments leak revenue, but an agent executing alone can
double-charge or retry fraud. Mine diagnoses and proposes; a Second
Opinion guardrail verifies consent, amount, duplicate and risk first.
Model routing: small model routine, large only on escalation.
