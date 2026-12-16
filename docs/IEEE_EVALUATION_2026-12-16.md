# IEEE-CIS real-data evaluation, 16 Dec 2026

Real transactions (Vesta e-commerce via Kaggle IEEE-CIS), not synthetic. Ankit joined the competition himself and supplied the data via Drive. Operating alpha 2%, chosen by Ankit 16 Dec 2026. Amounts are USD; false-positive review cost is the stated Rs 50/review assumption in INR, not converted.

- Rows: 590,540; fraud 20,663 (3.4990%); transaction columns 394; identity rows matched 144,233 (24.4%); features used 514.
- Time-ordered split by TransactionDT: train 354,324 (fraud 3.38%), calibration 118,108 (3.90%), test 118,108 (3.44%).
- Model: logistic regression (Adam, 10 epochs). Test ROC-AUC 0.8518, PR-AUC (average precision) 0.4139, ECE 0.0028, Brier 0.0255.
- Runtime: load/features 52.3s, train 5.3s, total 58.6s.

Claim (conformal Option A, reused from app/conformal.py): at most alpha of fraud transactions auto-pass, calibrated on fraud scores in the calibration split. No hard gates exist on this dataset, so the population is all transactions, unlike the synthetic gate-survivor layer.

| alpha | threshold | automation | fraud passed | fraud pass rate | precision flagged | recall flagged | FP | FP review cost (Rs, assumed) | fraud passed amount (USD) |
|---|---|---|---|---|---|---|---|---|---|
| 0.01 | 0.00358 | 12.20% | 81 | 1.99% | 0.0384 | 0.9801 | 99,713 | 4,985,650 | 6,500.52 |
| 0.02 | 0.005073 | 20.97% | 120 | 2.95% | 0.0423 | 0.9705 | 89,395 | 4,469,750 | 10,121.63 |
| 0.05 | 0.008491 | 37.53% | 256 | 6.30% | 0.0516 | 0.937 | 69,979 | 3,498,950 | 27,105.59 |

Baselines on the same test split:

- pass_all: automation 100.00%, fraud pass rate 100.00%, precision flagged None, recall flagged 0.0, FP 0, FP review cost Rs 0 assumed.
- fixed_threshold_0.5: automation 98.71%, fraud pass rate 73.55%, precision flagged 0.7072, recall flagged 0.2645, FP 445, FP review cost Rs 22,250 assumed.
- calibrated_alpha_0.02: automation 20.97%, fraud pass rate 2.95%, precision flagged 0.0423, recall flagged 0.9705, FP 89,395, FP review cost Rs 4,469,750 assumed.

## Interpretation

- The alpha 2% bound did not hold on the later test split: fraud pass rate 2.95% vs 2% target, with ROC-AUC falling from 0.8774 (calibration) to 0.8518 (test). That gap is distribution drift breaking exchangeability, not sampling noise at this test size. Reported, not tuned away.
- Automation at alpha 2% is only 20.97% and precision flagged 0.0423, because catching 97% of fraud with a logistic model means flagging most safe transactions. On all transactions with no hard-gate pre-filter, a 2% fraud-pass budget is operationally expensive. This is exactly why the agent layer puts deterministic gates first and applies the bound only to gate-survivors.
- Fixed 0.5 threshold is the opposite corner: high automation and precision, but most fraud passes. The calibrated threshold buys recall at large false-positive cost; it does not dominate.
- A stronger model (gradient boosting) would move this frontier; logistic regression here is a transparent baseline, not the ceiling.

## Limitations

- Fraud labels are delayed and biased by the provider's prior blocking decisions; transactions blocked upstream never appear with outcomes.
- Vesta e-commerce card transactions, not UPI, mandates, or AI-agent actions; this validates risk scoring and abstention on real transactions only.
- Many features are masked/anonymised (V1-V339, card/address codes); coefficients are not interpretable as real-world drivers.
- Kaggle competition rules restrict redistribution; data is not committed and results must be reproduced from a joined account's download.
- Conformal bound assumes calibration and test fraud scores are exchangeable; time-ordered split means drift can break it, which the test numbers show.
- Logistic regression is a deliberately simple model; gradient boosting scores higher on this benchmark, at the cost of interpretability.

Reproduce: join the Kaggle competition, place train_transaction.csv.zip and train_identity.csv.zip in data/ (gitignored), run `python3 -m app.ieee_evaluation`.

## Gradient boosting + rolling recalibration, 16 Dec 2026

LightGBM 4.7.0, 600 trees, lr 0.05, 63 leaves, fixed hyperparameters (no early stopping on calibration, to avoid leaking it into model selection). Same split and 514 features as logistic above.
- Test ROC-AUC 0.8915 (logistic 0.8518), PR-AUC 0.501 (logistic 0.4139), ECE 0.0084, Brier 0.0229. Calibration-split ROC-AUC 0.9286.
- Runtime: load/features 40.2s, train 158.0s, total 215.1s.

| alpha | model | threshold | automation | fraud pass rate | precision flagged | recall flagged | FP | FP cost Rs assumed |
|---|---|---|---|---|---|---|---|---|
| 0.01 | LightGBM | 0.002652 | 31.83% | 2.49% | 0.0492 | 0.9751 | 76,549 | 3,827,450 |
| 0.01 | logistic | 0.00358 | 12.20% | 1.99% | 0.0384 | 0.9801 | 99,713 | 4,985,650 |
| 0.02 | LightGBM | 0.00388 | 42.89% | 4.21% | 0.0577 | 0.9579 | 63,558 | 3,177,900 |
| 0.02 | logistic | 0.005073 | 20.97% | 2.95% | 0.0423 | 0.9705 | 89,395 | 4,469,750 |
| 0.05 | LightGBM | 0.006969 | 59.91% | 8.49% | 0.0785 | 0.9151 | 43,635 | 2,181,750 |
| 0.05 | logistic | 0.008491 | 37.53% | 6.30% | 0.0516 | 0.937 | 69,979 | 3,498,950 |

### Rolling recalibration at alpha 2% (6 weekly-equivalent test windows)

Threshold recalibrated before each window on fraud scores from calibration split + earlier test windows only. Assumes prior labels have arrived; real chargeback lag makes live results worse.

| window | days | cases | fraud | rolling threshold | rolling fraud pass | rolling automation | static fraud pass | static automation |
|---|---|---|---|---|---|---|---|---|
| 0 | 7.0 | 18,562 | 640 | 0.00388 | 3.12% | 43.41% | 3.12% | 43.41% |
| 1 | 7.0 | 21,477 | 663 | 0.003692 | 4.37% | 45.30% | 4.52% | 46.71% |
| 2 | 7.0 | 19,722 | 560 | 0.003572 | 4.82% | 40.67% | 5.36% | 42.94% |
| 3 | 7.0 | 21,099 | 741 | 0.003317 | 4.05% | 36.74% | 4.59% | 41.34% |
| 4 | 7.0 | 19,929 | 744 | 0.00314 | 2.96% | 34.13% | 3.76% | 40.02% |
| 5 | 6.87 | 17,319 | 716 | 0.003063 | 2.93% | 35.72% | 4.05% | 42.73% |

- Aggregate rolling: fraud pass 3.67%, automation 39.41%, FP 67,645, FP cost Rs 3,382,250 assumed.
- Aggregate static: fraud pass 4.21%, automation 42.89%, FP 63,558, FP cost Rs 3,177,900 assumed.

### Interpretation

- At alpha 2%, LightGBM automation 42.89% vs logistic 20.97%, fraud pass 4.21% vs logistic 2.95%: gradient boosting moves the frontier materially, as expected on this benchmark.
- The 2% bound fails worse for LightGBM than logistic (4.21% vs 2.95% fraud pass) despite better AUC: calibration-split AUC 0.9286 falls to 0.8915 on test, so drift is larger and the sharper model is more overconfident on the calibration period. Better ranking does not rescue a stale threshold.
- Rolling weekly recalibration partially repairs drift: fraud pass 4.21% static to 3.67% rolling, at automation cost 42.89% to 39.41% and about Rs 204,350 extra assumed FP review cost. It does not restore the 2% bound within six windows, and assumes prior labels arrived instantly, so live repair would be slower.

Reproduce: `.venv/bin/python -m app.ieee_gb_evaluation` (LightGBM in project venv; data in gitignored data/).
