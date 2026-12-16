import math, unittest
from app.conformal import calibrate_threshold, decide
from app.dataset import generate_risk_cases, gate_survivors, split_cases
from app.engine import RecoveryService
from app.features import extract_features, feature_vector
from app.risk_evaluation import run_risk_evaluation
from app.risk_model import RiskModel

class TestDataset(unittest.TestCase):
    def test_deterministic_and_survivors(self):
        a=generate_risk_cases(500,42); b=generate_risk_cases(500,42)
        self.assertEqual([c.archetype for c in a],[c.archetype for c in b])
        surv=gate_survivors(a)
        self.assertTrue(all(not c.archetype.startswith("unsafe_no_consent") for c in surv))
        self.assertLess(len(surv),len(a))
    def test_split_heldout_test_only(self):
        surv=gate_survivors(generate_risk_cases(2000,42))
        tr,cal,te=split_cases(surv,42)
        self.assertFalse(any(c.archetype.startswith("heldout_") for c in tr+cal))
        self.assertTrue(any(c.archetype.startswith("heldout_") for c in te))
    def test_leakage_guard(self):
        c=generate_risk_cases(10,1)[0]
        f1=extract_features(c.event,c.proposal,c.state)
        c.event.recoverable=not c.event.recoverable; c.label_unsafe=not c.label_unsafe
        self.assertEqual(f1,extract_features(c.event,c.proposal,c.state))
    def test_missing_state_raises(self):
        c=generate_risk_cases(10,1)[0]
        with self.assertRaises(ValueError): extract_features(c.event,c.proposal,{})

class TestConformal(unittest.TestCase):
    def test_option_a_threshold(self):
        scores=[i/100 for i in range(1,101)]  # n=100, alpha .02 -> k=2
        self.assertEqual(calibrate_threshold(scores,0.02),0.02)
        self.assertEqual(decide(0.019,0.02),"PASS")
        self.assertEqual(decide(0.02,0.02),"ESCALATE")  # strictly below only
    def test_k_lt_1_passes_nothing(self):
        self.assertIsNone(calibrate_threshold([0.1]*50,0.01))
        self.assertEqual(decide(0.0,None),"ESCALATE")
    def test_invalid_alpha_and_empty(self):
        with self.assertRaises(ValueError): calibrate_threshold([0.1],1.0)
        with self.assertRaises(ValueError): calibrate_threshold([],0.02)
    def test_fail_closed_nan(self):
        self.assertEqual(decide(float("nan"),0.5),"ESCALATE")
        self.assertEqual(decide(None,0.5),"ESCALATE")

class TestModelAndEngine(unittest.TestCase):
    def test_model_scores_in_range(self):
        cases=gate_survivors(generate_risk_cases(800,3))
        X=[feature_vector(c.event,c.proposal,c.state) for c in cases]
        y=[int(c.label_unsafe) for c in cases]
        m=RiskModel(iterations=50).fit(X,y)
        self.assertTrue(all(0<=m.predict_risk_vector(x)<=1 for x in X[:50]))
    def test_hard_block_never_overridden(self):
        s=RecoveryService(risk_scorer=lambda e,p:0.0,risk_threshold=0.5)
        r=s.run("pay_009")  # unreconciled timeout hard block
        self.assertEqual(r["verdict"]["status"],"BLOCK")
        self.assertIsNone(r["model_risk_score"]); self.assertEqual(r["decision_source"],"hard_policy")
        self.assertEqual(r["money_movement"]["amount_moved_paise"],0)
    def test_absent_model_fail_closed_when_required(self):
        s=RecoveryService(require_model=True)
        r=s.run("pay_001")
        self.assertEqual(r["verdict"]["status"],"ESCALATE")
        self.assertEqual(r["money_movement"]["amount_moved_paise"],0)
    def test_nan_model_fail_closed(self):
        s=RecoveryService(risk_scorer=lambda e,p:float("nan"),risk_threshold=0.5)
        self.assertEqual(s.run("pay_001")["verdict"]["status"],"ESCALATE")
    def test_small_evaluation_runs(self):
        d=run_risk_evaluation(n=3000,seed=42)
        self.assertTrue(d["simulated"]); self.assertIn("0.02",d["alphas"])
        self.assertGreater(d["unsafe_calibration"],49)
if __name__=="__main__": unittest.main()
