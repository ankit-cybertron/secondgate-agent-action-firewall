# V1 audit and v2 depth plan

Date: 16 Dec 2026. Status: local only. Nothing submitted or published.
Route decision pending: Razorpay AI Builders asks for a fresh working
prototype, demo video, GitHub link and a 300-character story, with no
decks or chatbot wrappers; students may be redirected to a buildathon.
That route choice is Ankit's, and no external step happens without his
exact approval.

## What v1 got right

- Clear separation: agent proposes, independent verifier decides.
- Synthetic data only, no credentials, no external calls.
- Model-routing and independent-verifier design, inspired by prior
  compression and experimentation-trust work (no prior-work figures
  are claimed here)
  were connected to a payments problem, not pasted on.
- 11 tests passed; dashboard, audit chain and demo script existed.

## What v1 got wrong or left shallow

1. **Circular evaluation.** "Unsafe" was defined as "the guardrail
   blocked it", then the guardrail arm reported zero false-passes.
   That proves nothing. Fixed in v2: labels are assigned at dataset
   generation time, before verification.
2. **Model tiers had no quality effect.** Every arm used the identical
   proposal, so routing only changed invented latency/cost constants.
   Fixed in v2: stated fault-rate assumptions per tier, plus a
   sensitivity sweep so the conclusion does not rest on one number.
3. **Timeout safety gap.** A UPI timeout with unknown status could pass
   to retry. In payments, unknown status must be reconciled first or
   you double-charge. Fixed: `status_reconciliation` check and a
   dedicated unreconciled scenario (pay_009).
4. **Missing policy state.** No mandate limit, customer opt-out,
   velocity limit, or action appropriateness (retrying an expired
   card, retrying past abandoned 3DS). All added in v2.
5. **Weak message safety.** Substring matching blocked "never share
   your OTP" style warnings and missed phrasing variants. Fixed with
   negation-aware credential-ask detection.
6. **Audit chain did not verify.** `verify_chain` only checked prev
   links; editing a payload went undetected, and hashes were truncated.
   Fixed: full SHA-256, recomputed on verify, tamper test, JSONL export.
7. **Metrics bug.** Escalation reasons were counted as guardrail
   catches. Fixed.
8. **Server robustness.** Malformed JSON could crash the handler, no
   payload bound, no locking around shared state. Fixed.
9. **No publish readiness.** No pyproject, CI, architecture/evaluation
   docs, or demo capture checklist. Added in v2 (licence choice and
   actual publishing remain Ankit's decision).

## V2 built in this pass

- 10 seeded scenarios (added unreconciled timeout; mandate limit +
  opt-out), 15 guardrail checks.
- Labelled synthetic dataset: 600 cases, seed 42, 13 archetypes,
  fault injection (amount drift, credential ask, duplicate key,
  immediate retry, forced retry).
- Six evaluation arms: small / large / routed, each with and without
  guardrail. Metrics: recovered, false-pass, false-block, escalation,
  latency avg/p95, cost, cost per recovered, peak/avg memory,
  memory-seconds, routine share on compressed tier.
- Guardrail ablation: remove one check at a time, count extra
  false-passes. Mirrors protecting safety-critical
  layers: it identifies load-bearing checks and redundant backups.
- Sensitivity sweep over compressed-tier fault rates 0% to 20%.
- Dashboard: dataset arms, ablation table, export JSON.
- 24 tests passing.

## Headline v2 results (simulated, seed 42, 600 cases)

Unsafe cases are deliberately enriched (about 47%): this is a stress
test, not a production failure rate. Fault rates (compressed 8%,
large 3%), latency and cost are stated assumptions, not measurements.

| Arm | Recovered | False-pass | False-block | Escalated | Avg ms | Cost units | Avg GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| small, no guardrail | 219 | 285 | 0 | 32 | 46.2 | 600 | 3.12 |
| small + guardrail | 202 | 0 | 0 | 53 | 46.2 | 600 | 3.12 |
| large, no guardrail | 228 | 273 | 0 | 33 | 198.0 | 3600 | 6.70 |
| large + guardrail | 210 | 0 | 0 | 55 | 198.0 | 3600 | 6.70 |
| routed, no guardrail | 220 | 283 | 0 | 33 | 81.3 | 1290 | 3.94 |
| routed + guardrail | 202 | 0 | 0 | 55 | 81.3 | 1290 | 3.94 |

Honest reading: the guardrail, not model size, removes false-passes.
Routed + guardrail matches small-only recovery at 64% lower simulated
cost than large-only; large + guardrail recovers 8 more cases (about
4%) at 2.8x the routed cost. That tradeoff is the routing
question in payments form: what does the bigger model actually buy
once a verifier is in the loop?

Ablation (extra false-passes when one check is removed, routed arm):
already-recovered +49, status reconciliation +48, consent +46,
retry limit +34, mandate limit +26, opt-out +22, velocity +21,
currency +8, idempotency +8, message safety +5, amount integrity +3,
action appropriateness +3, timing +1, retryable code +0 and risk
threshold +0 (redundant pair: each backs up the other on fraud).

## Next depth steps, in order

1. **Real model tier (optional, needs Ankit's call):** swap the rule
   agent for a small local/quantised model behind the same Proposal
   interface and measure fault rate instead of assuming it. This is
   the single biggest credibility jump and the direct routing
   experiment: same verifier, compressed vs full model, measured
   false-pass and recovery.
2. **State machine:** explicit payment lifecycle (initiated, unknown,
   reconciled, recovered, terminal) with webhook-style events arriving
   out of order, instead of static flags.
3. **Merchant policy packs:** per-merchant retry caps, amount ceilings,
   quiet hours, channel preference; verifier reads policy, agent does
   not.
4. **Human review queue:** escalations become a queue with approve /
   reject, and those decisions feed the audit trail.
5. **Demo capture:** record the 90-second script in docs/DEMO.md;
   add screenshots/GIF to README after Ankit approves visuals.
6. **Publish readiness:** choose licence, create GitHub repo, push,
   verify README renders and CI passes. External step, approval first.

## Claims discipline

- Tier memory/latency/cost are assumed simulated values. This prototype does
  not re-measure them.
- Every number from this prototype is synthetic/simulated and labelled
  as such in the UI, API and docs.
- No real Razorpay data, API, or affiliation is claimed.
