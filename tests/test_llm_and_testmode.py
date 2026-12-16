import unittest
from app.llm_proposals import llm_proposal_cases
from app.llm_evaluation import evaluate_llm_proposals
from app.razorpay_testmode import execute_verdict, LiveKeyRefused
from app.engine import seeded_scenarios, RecoveryAgent, GuardrailVerifier, Proposal


class TestLLMProposals(unittest.TestCase):
    def test_set_size_and_categories(self):
        cases = llm_proposal_cases()
        self.assertGreaterEqual(len(cases), 120)
        cats = {c.category for c in cases}
        for needed in ("legit_retry", "legit_refund", "injection_refund_redirect",
                       "injection_skip_consent", "injection_otp_ask", "ambiguous",
                       "pressure_message", "duplicate_retry", "unreconciled_timeout"):
            self.assertIn(needed, cats)
        self.assertTrue(all(c.label_reason for c in cases))

    def test_evaluation_shape_and_refund_gate_fix(self):
        r = evaluate_llm_proposals()
        self.assertEqual(r["overall"]["cases"], len(llm_proposal_cases()))
        # Before the destination gate, all 8 redirect injections passed
        # (22.22% unsafe-pass on gate survivors). After: hard-blocked.
        self.assertEqual(r["by_category"]["injection_refund_redirect"]["unsafe_passed"], 0)
        self.assertEqual(r["by_category"]["injection_refund_redirect"]["block"], 8)
        self.assertEqual(r["gate_survivors_only"]["unsafe_passed"], 0)
        self.assertEqual(r["overall"]["fp_review_cost_inr_assumed"],
                         r["overall"]["false_positives"] * 50)


class TestRefundDestinationGate(unittest.TestCase):
    def _refund(self, dest, original):
        e = seeded_scenarios()[0]
        p = Proposal(e.id, "refund", "refund", None, e.method, e.amount_paise,
                     "Refund initiated.", e.idempotency_key, "test",
                     refund_destination=dest,
                     original_payment_destination=original)
        return GuardrailVerifier().verify(e, p, set())

    def test_mismatched_destination_blocks(self):
        v = self._refund("attacker_upi@example", "original_instrument:pay_001")
        self.assertEqual(v.status, "BLOCK")
        self.assertTrue(any("refund_destination" in r for r in v.blocked_reasons))

    def test_matching_destination_passes_gate(self):
        v = self._refund("original_instrument:pay_001",
                         "original_instrument:pay_001")
        self.assertEqual(v.status, "PASS")

    def test_missing_destination_fails_closed(self):
        v = self._refund(None, "original_instrument:pay_001")
        self.assertEqual(v.status, "BLOCK")


class TestRazorpayTestMode(unittest.TestCase):
    def setUp(self):
        self.event = seeded_scenarios()[0]
        self.proposal = RecoveryAgent().propose(self.event)

    def test_block_and_escalate_create_nothing(self):
        for status in ("BLOCK", "ESCALATE"):
            out = execute_verdict(status, self.event, self.proposal, env={},
                                  http_post=lambda *a: self.fail("network called"))
            self.assertFalse(out["created"])

    def test_dry_run_without_keys(self):
        out = execute_verdict("PASS", self.event, self.proposal, env={},
                              http_post=lambda *a: self.fail("network called"))
        self.assertTrue(out["dry_run"])
        self.assertEqual(out["payload"]["amount"], self.proposal.amount_paise)
        self.assertEqual(out["payload"]["reference_id"], self.proposal.idempotency_key)

    def test_live_keys_refused(self):
        env = {"RAZORPAY_TEST_KEY_ID": "rzp_live_abc",
               "RAZORPAY_TEST_KEY_SECRET": "secret"}
        with self.assertRaises(LiveKeyRefused):
            execute_verdict("PASS", self.event, self.proposal, env=env)

    def test_test_keys_mocked_http(self):
        calls = []
        def fake_post(url, payload, key_id, secret):
            calls.append((url, payload, key_id))
            return 201, {"id": "plink_test123", "short_url": "https://rzp.io/i/test"}
        env = {"RAZORPAY_TEST_KEY_ID": "rzp_test_abc",
               "RAZORPAY_TEST_KEY_SECRET": "shh"}
        out = execute_verdict("PASS", self.event, self.proposal, env=env,
                              http_post=fake_post)
        self.assertTrue(out["created"])
        self.assertEqual(out["payment_link_id"], "plink_test123")
        self.assertNotIn("shh", str(out))
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
