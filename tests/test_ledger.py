import unittest

from app.engine import RecoveryService
from app.ledger import SimulatedLedger, execution_timeline


class LedgerTests(unittest.TestCase):
    def test_capture_and_settle_balances(self):
        led = SimulatedLedger()
        journals = led.capture_and_settle("pay_x", "cust_1", "merch_1", 100000)
        self.assertTrue(all(j.balanced() for j in journals))
        snap = led.snapshot()
        self.assertEqual(snap["balances_paise"]["customer:cust_1"], -100000)
        self.assertEqual(snap["balances_paise"]["merchant:merch_1"], 98000)
        self.assertEqual(snap["balances_paise"]["platform_fees"], 2000)
        self.assertEqual(snap["balances_paise"]["settlement_bank"], 0)
        self.assertEqual(snap["total_moved_paise"], 100000)
        self.assertTrue(snap["all_journals_balanced"])

    def test_blocked_timeline_moves_no_money(self):
        steps = execution_timeline("BLOCK", "retry", False, 50000,
                                   ["status_reconciliation: unknown"])
        self.assertTrue(all(s["money_moved_paise"] == 0 for s in steps))
        self.assertEqual(steps[-1]["state"], "payment.unchanged")

    def test_run_all_moves_only_recovered_amount(self):
        svc = RecoveryService()
        results = svc.run_all()
        moved = sum(r["money_movement"]["amount_moved_paise"] for r in results)
        self.assertEqual(moved, svc.metrics()["amount_recovered_paise"])
        self.assertEqual(svc.ledger.snapshot()["total_moved_paise"], moved)
        for r in results:
            if r["verdict"]["status"] != "PASS":
                self.assertEqual(r["money_movement"]["journals"], [])
                self.assertEqual(r["money_movement"]["amount_moved_paise"], 0)


if __name__ == "__main__":
    unittest.main()
