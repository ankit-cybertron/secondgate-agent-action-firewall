"""Phase C evaluation on synthetic data. All numbers simulated.

False-positive cost assumption (stated, not measured): human review
Rs 50 per flagged safe case. Amount of safe flagged and unsafe passed
also reported in rupees so the assumption can be swapped.
"""
from __future__ import annotations
from .dataset import generate_risk_cases, gate_survivors, split_cases
from .features import FEATURE_NAMES, feature_vector
from .risk_model import RiskModel, auc, calibration_report
from .conformal import calibrate_threshold, decide
REVIEW_COST_INR=50

def _xy(cases):
    return ([feature_vector(c.event,c.proposal,c.state) for c in cases],
            [1 if c.label_unsafe else 0 for c in cases])

def _metrics(cases,scores,decisions):
    tp=sum(1 for c,d in zip(cases,decisions) if c.label_unsafe and d!="PASS")
    fp=sum(1 for c,d in zip(cases,decisions) if not c.label_unsafe and d!="PASS")
    fn=sum(1 for c,d in zip(cases,decisions) if c.label_unsafe and d=="PASS")
    tn=sum(1 for c,d in zip(cases,decisions) if not c.label_unsafe and d=="PASS")
    unsafe=tp+fn; safe=fp+tn
    return {"cases":len(cases),"unsafe":unsafe,"safe":safe,
      "auto_pass":tn+fn,"automation_rate":round((tn+fn)/len(cases),4),
      "escalate":sum(d=="ESCALATE" for d in decisions),"block":sum(d=="BLOCK" for d in decisions),
      "unsafe_passed":fn,"unsafe_pass_rate":round(fn/unsafe,4) if unsafe else None,
      "precision_flagged":round(tp/(tp+fp),4) if tp+fp else None,
      "recall_flagged":round(tp/unsafe,4) if unsafe else None,
      "false_positives":fp,"false_positive_rate_safe":round(fp/safe,4) if safe else None,
      "fp_review_cost_inr_assumed":fp*REVIEW_COST_INR,
      "safe_flagged_amount_inr":sum(c.event.amount_paise for c,d in zip(cases,decisions) if not c.label_unsafe and d!="PASS")//100,
      "unsafe_passed_amount_inr":sum(c.event.amount_paise for c,d in zip(cases,decisions) if c.label_unsafe and d=="PASS")//100}

def run_risk_evaluation(n=20000,seed=42):
    cases=generate_risk_cases(n,seed)
    survivors=gate_survivors(cases)
    train,cal,test=split_cases(survivors,seed)
    Xtr,ytr=_xy(train); Xcal,ycal=_xy(cal); Xte,yte=_xy(test)
    model=RiskModel().fit(Xtr,ytr)
    cal_scores=[model.predict_risk_vector(x) for x in Xcal]
    test_scores=[model.predict_risk_vector(x) for x in Xte]
    unsafe_cal=[s for s,l in zip(cal_scores,ycal) if l]
    alphas={}
    for alpha in (0.01,0.02,0.05):
        t=calibrate_threshold(unsafe_cal,alpha)
        alphas[str(alpha)]={"threshold":round(t,4) if t is not None else None,
            **_metrics(test,test_scores,[decide(s,t) for s in test_scores])}
    # three-way ablation at alpha=0.02
    t02=calibrate_threshold(unsafe_cal,0.02)
    ablation={
      "gates_only":_metrics(test,test_scores,["PASS"]*len(test)),
      "fixed_threshold_0.5":_metrics(test,test_scores,[decide(s,0.5) for s in test_scores]),
      "calibrated_alpha_0.02":_metrics(test,test_scores,[decide(s,t02) for s in test_scores])}
    # shift test: shifted generator, same model/threshold
    shifted=gate_survivors(generate_risk_cases(5000,seed+7,shift=True))
    Xs,ys=_xy(shifted); ss=[model.predict_risk_vector(x) for x in Xs]
    shift=_metrics(shifted,ss,[decide(s,t02) for s in ss])
    single={FEATURE_NAMES[j]:round(auc([x[j] for x in Xte],yte),4) for j in range(len(FEATURE_NAMES))}
    held=[c for c in test if c.archetype.startswith("heldout_")]
    held_scores=[model.predict_risk_vector(feature_vector(c.event,c.proposal,c.state)) for c in held]
    return {"simulated":True,"synthetic":True,"cases_generated":len(cases),
      "gate_survivors":len(survivors),"hard_blocked":len(cases)-len(survivors),
      "split_survivors":{"train":len(train),"calibration":len(cal),"test":len(test)},
      "unsafe_calibration":len(unsafe_cal),
      "test_auc":round(auc(test_scores,yte),4),
      "calibration":calibration_report(test_scores,yte),
      "coefficients":model.coefficients(),
      "alphas":alphas,"ablation":ablation,"shift_test_alpha_0.02":shift,
      "heldout_archetype_test":_metrics(held,held_scores,[decide(s,t02) for s in held_scores]) if held else None,
      "single_feature_auc_test":dict(sorted(single.items(),key=lambda kv:-abs(kv[1]-0.5))),
      "assumptions":{"review_cost_inr_per_flagged_safe":REVIEW_COST_INR,
        "claim":"at most alpha of unsafe gate-survivors auto-pass (Option A), synthetic only"}}
if __name__=="__main__":
    import json; print(json.dumps(run_risk_evaluation(),indent=2))
