import unittest

import numpy as np

from app.conformal import calibrate_threshold
from app.ieee_evaluation import (
    average_precision,
    calibration_metrics,
    decision_metrics,
    predict_scores,
    roc_auc,
    time_split_bounds,
    train_logistic_adam,
)


class TestIeeeEvaluation(unittest.TestCase):
    def test_time_split_bounds(self):
        self.assertEqual(time_split_bounds(1000), (600, 800))
        self.assertEqual(time_split_bounds(590540), (354324, 472432))

    def test_roc_auc_known_values(self):
        self.assertEqual(roc_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0)
        self.assertEqual(roc_auc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]), 0.0)
        self.assertAlmostEqual(roc_auc([0.5, 0.5], [0, 1]), 0.5)

    def test_average_precision(self):
        self.assertAlmostEqual(average_precision([0.9, 0.8, 0.1], [1, 1, 0]), 1.0)
        self.assertAlmostEqual(average_precision([0.9, 0.8, 0.1], [0, 1, 1]),
                               (1 / 2 + 2 / 3) / 2)

    def test_calibration_metrics_perfect(self):
        m = calibration_metrics([0.0, 0.0, 1.0, 1.0], [0, 0, 1, 1])
        self.assertEqual(m["ece"], 0.0)
        self.assertEqual(m["brier"], 0.0)

    def test_conformal_integration_alpha(self):
        # 999 unsafe calibration scores uniform on (0,1): alpha 2% ->
        # k=floor(0.02*1000)=20 -> threshold = 20th smallest = 0.020
        unsafe_cal = [(i + 1) / 1000 for i in range(999)]
        threshold = calibrate_threshold(unsafe_cal, 0.02)
        self.assertAlmostEqual(threshold, 0.020)
        y = np.array([1, 1, 0, 0])
        scores = np.array([0.01, 0.5, 0.01, 0.95])
        amounts = np.array([10.0, 20.0, 30.0, 40.0])
        m = decision_metrics(y, scores, threshold, amounts)
        self.assertEqual(m["fraud_passed"], 1)
        self.assertEqual(m["fraud_pass_rate"], 0.5)
        self.assertEqual(m["false_positives"], 1)
        self.assertEqual(m["fp_review_cost_inr_assumed"], 50)
        self.assertEqual(m["fraud_passed_amount_usd"], 10.0)
        self.assertEqual(m["block"], 1)  # 0.95 >= 0.90
        self.assertEqual(m["escalate"], 1)

    def test_pass_all_baseline(self):
        m = decision_metrics([1, 0], [0.99, 0.99], "pass_all", [5.0, 7.0])
        self.assertEqual(m["automation_rate"], 1.0)
        self.assertEqual(m["fraud_pass_rate"], 1.0)
        self.assertEqual(m["false_positives"], 0)

    def test_logistic_learns_separable(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(2000, 4)).astype(np.float32)
        y = (X[:, 0] + X[:, 1] > 0).astype(np.int8)
        w, b, history = train_logistic_adam(X, y, epochs=10, batch=256)
        scores = predict_scores(X, w, b)
        self.assertGreater(roc_auc(scores, y), 0.95)
        self.assertLess(history[-1]["train_log_loss"], history[0]["train_log_loss"])


if __name__ == "__main__":
    unittest.main()
