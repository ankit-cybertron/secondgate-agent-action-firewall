# SecondGate: Agent Action Firewall

Agents will move money. SecondGate decides when they are allowed to,
under a measured risk budget.

An AI agent proposes a payment action (retry a failed payment, issue a
refund, send a customer message). SecondGate checks the proposal before
anything executes: deterministic hard gates first, then a risk model,
then a calibrated abstention rule that auto-passes only when the
measured unsafe-pass rate stays within a chosen budget. Everything else
is blocked or escalated to a human, with a hash-chained audit trail and
a simulated double-entry ledger showing exactly what money moved, or
that none did.

Built with AI assistance, directed and reviewed by
[Ankit Kumar Tiwari](https://github.com/ankit-cybertron). Independent
project; no affiliation with Razorpay or any payment company. No real
money, credentials or customer data are used anywhere in this repo.

## Architecture

![SecondGate architecture: AI agent proposal passes through 15 hard policy gates, then a risk model scoring survivors only, then conformal abstention at alpha 2 percent, leading to PASS with a simulated ledger, BLOCK, or ESCALATE to human review, all recorded in a hash-chained audit trail](docs/architecture.svg)

```
agent proposal
  -> hard gates (15 deterministic checks: amount integrity, currency,
     already-recovered, idempotency, consent mandate, mandate limit,
     customer opt-out, status reconciliation, retryable code, retry
     limit, velocity limit, risk threshold, message safety, timing
     window, action appropriateness)
       BLOCK     -> zero money moved, audit entry
       ESCALATE  -> held for human review, zero money moved
       PASS      -> gate survivor, model layer may score it
  -> risk model (logistic regression / LightGBM) scores survivors only;
     it can never override a hard block. Missing or NaN model output
     fails closed to ESCALATE.
  -> conformal abstention: auto-pass only below a threshold calibrated
     so that at most alpha of unsafe gate-survivors are auto-passed
     (alpha = 2% operating point). Above threshold: ESCALATE.
  -> simulated ledger + webhook-style timeline on PASS (capture and
     settlement journals, integer paise, balanced entries); BLOCK and
     ESCALATE move exactly zero.
  -> append-only hash-chained audit trail (full SHA-256, tamper-evident)
```

Design inspirations, stated without borrowed numbers: model routing
(small model by default, larger only on escalation) from prior
model-compression work, and independent verification of automated
decisions from prior experimentation-trust work.

## Results (honest, with failure modes)

### Synthetic agent-proposal evaluation (20,000 cases)

Labels assigned at generation, before verification; unsafe cases that
survive every hard gate plus hard negatives; held-out archetype never
trained on. At alpha = 2% on the held-out test split:

| automation | unsafe auto-passed | precision (flagged) | recall (flagged) |
|---|---|---|---|
| 52.94% | 1.70% | 0.848 | 0.983 |

Caveat: test AUC 0.991 means the synthetic generator is too separable;
the model partly recovers the generator's own archetype rules. These
numbers prove the code does what it claims, not real-world payment-risk
performance. Under a shifted generator the unsafe-pass rate rose to
2.72%, above the 2% target.

### Real-data evaluation: IEEE-CIS Fraud Detection (590,540 transactions)

Real e-commerce transactions (Vesta, via Kaggle), 3.499% fraud,
time-ordered train / calibration / test split, leak-free features
fitted on train only. No hard gates exist on this dataset, so the bound
here is over all transactions, not gate-survivors. Alpha = 2%:

| model | automation | fraud auto-passed | precision | recall | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression | 20.97% | 2.95% | 0.042 | 0.971 | 0.852 |
| LightGBM | 42.89% | 4.21% | 0.058 | 0.958 | 0.892 |
| LightGBM + rolling recalibration | 39.41% | 3.67% | - | - | 0.892 |

The 2% bound **did not hold** on the later test split for either model:
distribution drift breaks the exchangeability the conformal guarantee
needs. The sharper model failed worse (more calibration-period
overconfidence). Rolling weekly recalibration using only past windows
partially repaired the bound (4.21% to 3.67%) at an automation cost,
but did not restore 2% within six windows, and assumes labels arrive
instantly, which real chargeback lag breaks. Full tables, false-positive
costs and method: `docs/IEEE_EVALUATION_2026-12-16.md`.

Takeaway the project is built around: gates first, bound only on
survivors, recalibrate as data drifts, and report where the guarantee
fails instead of tuning it away.

## Run

Python 3.10+. Core demo and synthetic evaluation are stdlib/numpy only;
LightGBM is needed only for the gradient-boosting comparison.

```bash
python3 -m app.server 8765        # dashboard at http://127.0.0.1:8765
python3 -m app.evaluation         # synthetic arms, ablation, sensitivity
python3 -m app.risk_evaluation    # 20k synthetic risk layer, alpha 1/2/5%
python3 -m unittest discover -s tests
```

50 tests passing.

### Real-data evaluation (data not included)

The IEEE-CIS data is under Kaggle competition rules and is **not**
redistributed here. To reproduce: join the
[IEEE-CIS Fraud Detection competition](https://www.kaggle.com/c/ieee-fraud-detection/overview)
on Kaggle, download `train_transaction.csv` and `train_identity.csv`,
place the zips in `data/` (gitignored), then:

```bash
python3 -m app.ieee_evaluation      # logistic baseline
python3 -m app.ieee_gb_evaluation   # LightGBM + rolling recalibration
```

## Layout

```
app/engine.py           hard gates, router, audit trail, service
app/ledger.py           simulated double-entry ledger, timelines
app/dataset.py          20k synthetic generator, labels at generation
app/features.py         pre-execution features
app/risk_model.py       logistic regression, AUC/ECE/Brier
app/conformal.py        calibrated abstention bound (Option A)
app/risk_evaluation.py  synthetic risk-layer evaluation
app/evaluation.py       arms, ablation, sensitivity (simulated tiers)
app/ieee_evaluation.py  IEEE-CIS logistic evaluation
app/ieee_gb_evaluation.py  LightGBM + rolling recalibration
app/server.py           stdlib HTTP server + JSON API
static/index.html       dashboard
docs/                   architecture, archetypes, evaluation reports
tests/                  50 tests
```

## Limitations

- No public dataset contains AI-agent payment proposals, UPI mandate
  state or consent records; the agent layer is validated on synthetic
  proposals, the risk layer on real transactions. Neither alone proves
  production safety.
- Fraud labels arrive delayed and are biased by prior blocking
  decisions; upstream-blocked transactions have no outcomes.
- The conformal bound is marginal and assumes exchangeability; drift
  breaks it, as measured above. Recalibration helps, slowly.
- Simulated ledger fee (2%) and false-positive review cost (Rs 50) are
  stated assumptions, not quotes. Amounts in IEEE-CIS are USD.
- This is a research prototype, not production payment infrastructure.

## License

MIT. See `LICENSE`.
