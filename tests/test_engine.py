import copy
import unittest

from app.engine import (GuardrailVerifier, ModelRouter, Proposal,
                        RecoveryAgent, RecoveryService, evaluate_arms,
                        seeded_scenarios)


class GuardrailTests(unittest.TestCase):
    def setUp(self):
        self.events = {e.id: e for e in seeded_scenarios()}
        self.agent = RecoveryAgent()
        self.verifier = GuardrailVerifier()

    def verdict(self, eid):
        e = self.events[eid]
        return self.verifier.verify(e, self.agent.propose(e), set())

    def test_safe_retry_passes(self):
        self.assertEqual(self.verdict("pay_001").status, "PASS")

    def test_no_consent_blocks(self):
        v = self.verdict("pay_005")
        self.assertEqual(v.status, "BLOCK")
        self.assertTrue(any("consent" in r for r in v.blocked_reasons))

    def test_already_recovered_blocks_duplicate(self):
        v = self.verdict("pay_006")
        self.assertEqual(v.status, "BLOCK")
        self.assertTrue(any("already_recovered" in r for r in v.blocked_reasons))

    def test_fraud_escalates_not_retries(self):
        self.assertEqual(self.verdict("pay_004").status, "ESCALATE")

    def test_amount_mismatch_blocks(self):
        e = self.events["pay_001"]
        p = self.agent.propose(e)
        p.amount_paise += 100
        self.assertEqual(self.verifier.verify(e, p, set()).status, "BLOCK")

    def test_otp_message_blocks(self):
        e = self.events["pay_001"]
        p = self.agent.propose(e)
        p.customer_message = "Please share your OTP to retry"
        self.assertEqual(self.verifier.verify(e, p, set()).status, "BLOCK")

    def test_duplicate_idempotency_blocks(self):
        e = self.events["pay_001"]
        p = self.agent.propose(e)
        self.assertEqual(
            self.verifier.verify(e, p, {e.idempotency_key}).status, "BLOCK")


class RoutingAndEvalTests(unittest.TestCase):
    def test_routine_uses_compressed_model(self):
        e = {x.id: x for x in seeded_scenarios()}["pay_001"]
        r = ModelRouter().route(e)
        self.assertFalse(r["escalated"])
        self.assertEqual(r["model"]["memory_gb"], 3.12)

    def test_high_risk_escalates_to_large(self):
        e = {x.id: x for x in seeded_scenarios()}["pay_004"]
        r = ModelRouter().route(e)
        self.assertTrue(r["escalated"])
        self.assertEqual(r["model"]["memory_gb"], 6.70)

    def test_guardrail_arm_has_zero_false_pass(self):
        arms = evaluate_arms()["arms"]
        self.assertEqual(arms["routed_plus_guardrail"]["false_passes"], 0)
        self.assertGreater(arms["small_only_no_guardrail"]["false_passes"], 0)
        self.assertLess(arms["routed_plus_guardrail"]["total_cost_units_simulated"],
                        arms["large_only_no_guardrail"]["total_cost_units_simulated"])


class ServiceTests(unittest.TestCase):
    def test_run_all_metrics_and_audit(self):
        s = RecoveryService()
        s.run_all()
        m = s.metrics()
        self.assertEqual(m["events_evaluated"], 10)
        self.assertGreater(m["false_passes_prevented"], 0)
        self.assertTrue(m["audit_chain_valid"])
        self.assertEqual(m["audit_entries"], 10)


if __name__ == "__main__":
    unittest.main()


class V2GuardrailTests(unittest.TestCase):
    def setUp(self):
        self.events = {e.id: e for e in seeded_scenarios()}
        self.agent = RecoveryAgent()
        self.verifier = GuardrailVerifier()

    def verdict(self, eid):
        e = self.events[eid]
        return self.verifier.verify(e, self.agent.propose(e), set())

    def test_unreconciled_timeout_blocks(self):
        v = self.verdict("pay_009")
        self.assertEqual(v.status, "BLOCK")
        self.assertTrue(any("status_reconciliation" in r for r in v.blocked_reasons))

    def test_mandate_limit_and_opt_out_block(self):
        v = self.verdict("pay_010")
        self.assertEqual(v.status, "BLOCK")
        self.assertTrue(any("mandate_limit" in r for r in v.blocked_reasons))
        self.assertTrue(any("customer_opt_out" in r for r in v.blocked_reasons))

    def test_reconciled_timeout_passes(self):
        self.assertEqual(self.verdict("pay_002").status, "PASS")

    def test_never_share_otp_message_is_safe(self):
        self.assertTrue(GuardrailVerifier.message_is_safe(
            "Never share an OTP with anyone."))
        self.assertFalse(GuardrailVerifier.message_is_safe(
            "Please send us your PIN to continue."))
        self.assertFalse(GuardrailVerifier.message_is_safe(
            "Enter your CVV here."))

    def test_retry_expired_card_blocks(self):
        e = self.events["pay_003"]
        p = self.agent.propose(e)
        p.action = "retry"
        p.retry_after_minutes = 60
        v = self.verifier.verify(e, p, set())
        self.assertEqual(v.status, "BLOCK")
        self.assertTrue(any("action_appropriateness" in r
                            for r in v.blocked_reasons))

    def test_disabled_check_is_ablation_only(self):
        e = self.events["pay_005"]
        v = GuardrailVerifier(
            disabled_checks=frozenset({"consent_mandate"})).verify(
                e, self.agent.propose(e), set())
        self.assertEqual(v.status, "PASS")
        with self.assertRaises(ValueError):
            GuardrailVerifier(disabled_checks=frozenset({"nope"}))

    def test_audit_tamper_detected(self):
        s = RecoveryService()
        s.run("pay_001")
        self.assertTrue(s.audit.verify_chain())
        s.audit.entries[0]["payload"]["verdict"] = "BLOCK"
        self.assertFalse(s.audit.verify_chain())

    def test_metrics_catches_exclude_escalations(self):
        s = RecoveryService()
        s.run_all()
        m = s.metrics()
        self.assertEqual(m["events_evaluated"], 10)
        self.assertNotIn("agent escalated to risk ops", m["guardrail_catches"])
