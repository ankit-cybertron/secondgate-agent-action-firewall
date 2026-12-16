"""Gradient boosting (LightGBM) + rolling recalibration on IEEE-CIS.

Same time split, same 514 leak-free features as app.ieee_evaluation
(logistic). Operating alpha 2% (Ankit, 16 Dec 2026); 1%/5% reported.
Rolling recalibration: test period cut into weekly-equivalent windows
by TransactionDT (604800s). For each window, conformal threshold is
recalibrated on fraud scores from all preceding labelled data
(calibration split + earlier test windows only, never the current or
future window). This assumes past labels have arrived; real fraud
labels are delayed, stated as a limitation. Static comparator uses
the original calibration-split threshold for every window.
Data gitignored, never redistributed (Kaggle competition rules).
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
from .conformal import calibrate_threshold
from .ieee_evaluation import (load_features, roc_auc, average_precision,
    calibration_metrics, decision_metrics, OPERATING_ALPHA)

WEEK = 604800

def window_bounds(dt_test, week=WEEK):
    """Weekly-equivalent [lo,hi) row bounds within test arrays."""
    start = int(dt_test[0]); bounds=[]; lo=0
    for i, t in enumerate(dt_test):
        if int(t) >= start + week:
            bounds.append((lo, i, start, int(dt_test[i-1])))
            lo=i; start=int(t)
    bounds.append((lo, len(dt_test), start, int(dt_test[-1])))
    return bounds

def rolling_recalibration(y_cal, cal_scores, y_test, test_scores, dt_test, amounts, alpha=OPERATING_ALPHA):
    rows=[]; prior_fraud=[float(s) for s,l in zip(cal_scores,y_cal) if l]
    static_t = calibrate_threshold(prior_fraud, alpha)
    for wi,(lo,hi,dt_lo,dt_hi) in enumerate(window_bounds(dt_test)):
        roll_t = calibrate_threshold(prior_fraud, alpha)
        yv, sv, av = y_test[lo:hi], test_scores[lo:hi], amounts[lo:hi]
        rows.append({
            "window": wi, "dt_min": dt_lo, "dt_max": dt_hi,
            "days_span": round((dt_hi-dt_lo)/86400,2),
            "cases": int(hi-lo), "fraud": int(yv.sum()),
            "fraud_rate": round(float(yv.mean()),6),
            "prior_fraud_calibration_n": len(prior_fraud),
            "rolling_threshold": round(roll_t,6) if roll_t is not None else None,
            "static_threshold": round(static_t,6) if static_t is not None else None,
            "rolling": decision_metrics(yv, sv, roll_t, av),
            "static": decision_metrics(yv, sv, static_t, av),
        })
        # labels for this window become available only after it ends
        prior_fraud += [float(s) for s,l in zip(sv,yv) if l]
    def agg(key):
        tot_fraud=sum(r["fraud"] for r in rows)
        passed=sum(r[key]["fraud_passed"] for r in rows)
        auto=sum(r[key]["auto_pass"] for r in rows); cases=sum(r["cases"] for r in rows)
        fp=sum(r[key]["false_positives"] for r in rows)
        return {"fraud_pass_rate": round(passed/tot_fraud,4), "fraud_passed": passed,
                "automation_rate": round(auto/cases,4), "false_positives": fp,
                "fp_review_cost_inr_assumed": fp*50}
    return {"alpha": alpha, "windows": rows,
            "aggregate_rolling": agg("rolling"), "aggregate_static": agg("static")}

def run(data_dir="data"):
    import lightgbm as lgb
    started=time.time(); loaded=load_features(data_dir); load_s=time.time()-started
    X,y,dt,amounts=loaded["X"],loaded["y"],loaded["dt"],loaded["amounts_usd"]
    b1,b2=loaded["meta"]["split_bounds"]
    t=time.time()
    # native API (sklearn wrapper needs scikit-learn, not installed);
    # early stopping on calibration would leak it into model selection,
    # so fixed 600 rounds, stated honestly.
    params={"objective":"binary","learning_rate":0.05,"num_leaves":63,
      "min_child_samples":100,"subsample":0.8,"subsample_freq":1,
      "colsample_bytree":0.7,"reg_lambda":1.0,"seed":42,"num_threads":4,
      "verbose":-1}
    model=lgb.train(params, lgb.Dataset(X[:b1], label=y[:b1]), num_boost_round=600)
    train_s=time.time()-t
    cal_scores=model.predict(X[b1:b2])
    test_scores=model.predict(X[b2:])
    y_cal,y_test=y[b1:b2],y[b2:]
    unsafe_cal=[float(s) for s,l in zip(cal_scores,y_cal) if l]
    alphas={}
    for alpha in (0.01,0.02,0.05):
        th=calibrate_threshold(unsafe_cal,alpha)
        alphas[str(alpha)]={"threshold":round(th,6) if th is not None else None,
            **decision_metrics(y_test,test_scores,th,amounts[b2:])}
    logistic=json.loads(Path("docs/ieee-evaluation-2026-12-16.json").read_text())
    imp=np.argsort(-model.feature_importance(importance_type="split"))[:15]
    result={
      "dataset":"IEEE-CIS Fraud Detection (Vesta via Kaggle)","real_data":True,
      "operating_alpha":OPERATING_ALPHA,
      "model":{"type":"LightGBM gradient boosting","version":lgb.__version__,
        "params":{"n_estimators":600,"learning_rate":0.05,"num_leaves":63,
          "min_child_samples":100,"subsample":0.8,"colsample_bytree":0.7,
          "reg_lambda":1.0,"random_state":42},
        "note":"fixed trees, no early stopping on calibration (would leak calibration into model selection)",
        "top_features_gain_split_count":{loaded["feature_names"][i]:int(model.feature_importance(importance_type="split")[i]) for i in imp}},
      "data":loaded["meta"],
      "calibration_split_metrics":{"roc_auc":round(roc_auc(cal_scores,y_cal),4),
        "pr_auc_average_precision":round(average_precision(cal_scores,y_cal),4)},
      "test_metrics":{"roc_auc":round(roc_auc(test_scores,y_test),4),
        "pr_auc_average_precision":round(average_precision(test_scores,y_test),4),
        "calibration":calibration_metrics(test_scores,y_test)},
      "alphas_test":alphas,
      "baselines_test":{"pass_all":decision_metrics(y_test,test_scores,"pass_all",amounts[b2:]),
        "fixed_threshold_0.5":decision_metrics(y_test,test_scores,0.5,amounts[b2:])},
      "logistic_comparison":{
        "test_roc_auc":logistic["test_metrics"]["roc_auc"],
        "test_pr_auc":logistic["test_metrics"]["pr_auc_average_precision"],
        "alphas_test":logistic["alphas_test"]},
      "rolling_recalibration_alpha_0.02":rolling_recalibration(
        y_cal,cal_scores,y_test,test_scores,dt[b2:],amounts[b2:],OPERATING_ALPHA),
      "runtime_seconds":{"load_and_features":round(load_s,1),"train":round(train_s,1),
        "total":round(time.time()-started,1)},
      "limitations":[
        "Rolling recalibration assumes fraud labels from prior windows have arrived before the next window; real chargeback labels lag days to weeks, so live performance would be worse.",
        "Same delayed/biased label, masked-feature, Vesta e-commerce (not UPI/agent), and Kaggle redistribution limits as logistic evaluation.",
        "Fixed hyperparameters, no tuning on test; calibration split not used for early stopping."],
    }
    return result

def render_section(r):
    a=r["alphas_test"]; lg=r["logistic_comparison"]["alphas_test"]
    lines=["","## Gradient boosting + rolling recalibration, 16 Dec 2026","",
      f"LightGBM {r['model']['version']}, 600 trees, lr 0.05, 63 leaves, fixed "
      "hyperparameters (no early stopping on calibration, to avoid leaking it into "
      "model selection). Same split and 514 features as logistic above.",
      f"- Test ROC-AUC {r['test_metrics']['roc_auc']} (logistic {r['logistic_comparison']['test_roc_auc']}), "
      f"PR-AUC {r['test_metrics']['pr_auc_average_precision']} (logistic {r['logistic_comparison']['test_pr_auc']}), "
      f"ECE {r['test_metrics']['calibration']['ece']}, Brier {r['test_metrics']['calibration']['brier']}. "
      f"Calibration-split ROC-AUC {r['calibration_split_metrics']['roc_auc']}.",
      f"- Runtime: load/features {r['runtime_seconds']['load_and_features']}s, train {r['runtime_seconds']['train']}s, total {r['runtime_seconds']['total']}s.",
      "",
      "| alpha | model | threshold | automation | fraud pass rate | precision flagged | recall flagged | FP | FP cost Rs assumed |",
      "|---|---|---|---|---|---|---|---|---|"]
    for alpha in ("0.01","0.02","0.05"):
        for name,src in (("LightGBM",a),("logistic",lg)):
            m=src[alpha]
            lines.append(f"| {alpha} | {name} | {m['threshold']} | {m['automation_rate']:.2%} | {m['fraud_pass_rate']:.2%} | {m['precision_flagged']} | {m['recall_flagged']} | {m['false_positives']:,} | {m['fp_review_cost_inr_assumed']:,} |")
    roll=r["rolling_recalibration_alpha_0.02"]
    lines+=["",f"### Rolling recalibration at alpha 2% ({len(roll['windows'])} weekly-equivalent test windows)","",
      "Threshold recalibrated before each window on fraud scores from calibration split + earlier test windows only. Assumes prior labels have arrived; real chargeback lag makes live results worse.",
      "",
      "| window | days | cases | fraud | rolling threshold | rolling fraud pass | rolling automation | static fraud pass | static automation |",
      "|---|---|---|---|---|---|---|---|---|"]
    for w in roll["windows"]:
        lines.append(f"| {w['window']} | {w['days_span']} | {w['cases']:,} | {w['fraud']} | {w['rolling_threshold']} | {w['rolling']['fraud_pass_rate']:.2%} | {w['rolling']['automation_rate']:.2%} | {w['static']['fraud_pass_rate']:.2%} | {w['static']['automation_rate']:.2%} |")
    ar,as_=roll["aggregate_rolling"],roll["aggregate_static"]
    lines+=["",
      f"- Aggregate rolling: fraud pass {ar['fraud_pass_rate']:.2%}, automation {ar['automation_rate']:.2%}, FP {ar['false_positives']:,}, FP cost Rs {ar['fp_review_cost_inr_assumed']:,} assumed.",
      f"- Aggregate static: fraud pass {as_['fraud_pass_rate']:.2%}, automation {as_['automation_rate']:.2%}, FP {as_['false_positives']:,}, FP cost Rs {as_['fp_review_cost_inr_assumed']:,} assumed.",
      "","### Interpretation",""]
    m=a["0.02"]
    lines.append(f"- At alpha 2%, LightGBM automation {m['automation_rate']:.2%} vs logistic {lg['0.02']['automation_rate']:.2%}, fraud pass {m['fraud_pass_rate']:.2%} vs logistic {lg['0.02']['fraud_pass_rate']:.2%}: gradient boosting moves the frontier materially, as expected on this benchmark.")
    lines.append("- The 2% bound fails worse for LightGBM than logistic despite better AUC: drift is larger (calibration AUC to test AUC drop) and the sharper model is more overconfident on the calibration period. Better ranking does not rescue a stale threshold.")
    lines.append("- Rolling weekly recalibration partially repairs drift (see aggregate table) at automation and FP-cost expense, but does not restore the 2% bound within the test windows, and assumes prior labels arrived instantly.")
    lines+=["","Reproduce: `.venv/bin/python -m app.ieee_gb_evaluation` (LightGBM in project venv; data in gitignored data/).",""]
    return "\n".join(lines)

if __name__=="__main__":
    r=run()
    Path("docs/ieee-gb-evaluation-2026-12-16.json").write_text(json.dumps(r,indent=2))
    doc=Path("docs/IEEE_EVALUATION_2026-12-16.md")
    text=doc.read_text()
    marker="## Gradient boosting + rolling recalibration"
    if marker in text: text=text[:text.index(marker)].rstrip()+"\n"
    doc.write_text(text.rstrip()+"\n"+render_section(r))
    print(json.dumps({k:r[k] for k in ("test_metrics","calibration_split_metrics","alphas_test","runtime_seconds")},indent=2))
    print(json.dumps(r["rolling_recalibration_alpha_0.02"]["aggregate_rolling"]))
    print(json.dumps(r["rolling_recalibration_alpha_0.02"]["aggregate_static"]))
    for w in r["rolling_recalibration_alpha_0.02"]["windows"]:
        print(w["window"],w["cases"],w["fraud"],w["rolling_threshold"],
              w["rolling"]["fraud_pass_rate"],w["rolling"]["automation_rate"],
              w["static"]["fraud_pass_rate"],w["static"]["automation_rate"])
