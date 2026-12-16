import unittest
import numpy as np
from app.ieee_gb_evaluation import window_bounds, rolling_recalibration, WEEK

class TestGBEvaluation(unittest.TestCase):
    def test_window_bounds_weekly(self):
        dt=np.array([0,100,WEEK,WEEK+10,2*WEEK+5])
        b=window_bounds(dt)
        self.assertEqual([(lo,hi) for lo,hi,_,_ in b],[(0,2),(2,4),(4,5)])
    def test_rolling_uses_past_only(self):
        # calibration fraud scores high; first window fraud score low
        # (passes), second window threshold must drop after seeing it
        y_cal=np.array([1]*100+[0]*100); cal=np.array([0.9]*100+[0.1]*100)
        y_test=np.array([1,0,1,0]); scores=np.array([0.01,0.01,0.01,0.01])
        dt=np.array([0,10,WEEK,WEEK+10]); amounts=np.ones(4)*10
        r=rolling_recalibration(y_cal,cal,y_test,scores,dt,amounts,0.01)
        self.assertEqual(len(r["windows"]),2)
        self.assertLess(r["windows"][1]["rolling_threshold"],
                        r["windows"][0]["rolling_threshold"])
        self.assertEqual(r["windows"][0]["prior_fraud_calibration_n"],100)
        self.assertEqual(r["windows"][1]["prior_fraud_calibration_n"],101)
    def test_aggregate_counts(self):
        y_cal=np.array([1]*100); cal=np.array([0.9]*100)
        y_test=np.array([1,0]); scores=np.array([0.95,0.01])
        dt=np.array([0,10]); amounts=np.ones(2)
        r=rolling_recalibration(y_cal,cal,y_test,scores,dt,amounts,0.01)
        self.assertEqual(r["aggregate_rolling"]["fraud_passed"],0)
        self.assertEqual(r["aggregate_rolling"]["automation_rate"],0.5)
if __name__=="__main__": unittest.main()
