import unittest

from app.evaluation import ablation, evaluate_dataset, generate_cases, sensitivity


class DatasetTests(unittest.TestCase):
    def test_deterministic_generation(self):
        a = generate_cases(50, seed=7)
        b = generate_cases(50, seed=7)
        self.assertEqual([c.archetype for c in a], [c.archetype for c in b])
        self.assertEqual([c.fault_draw for c in a], [c.fault_draw for c in b])

    def test_labels_independent_of_verifier(self):
        d = evaluate_dataset(n=600, seed=42)
        self.assertIn("before verification", d["labels"])
        arms = d["arms"]
        self.assertEqual(set(arms), {
            "small_no_guardrail", "small_plus_guardrail",
            "large_no_guardrail", "large_plus_guardrail",
            "routed_no_guardrail", "routed_plus_guardrail"})
        # Guardrail removes false-passes in every tier.
        for tier in ("small", "large", "routed"):
            self.assertEqual(arms[f"{tier}_plus_guardrail"]["false_passes"], 0)
            self.assertGreater(arms[f"{tier}_no_guardrail"]["false_passes"], 100)
            self.assertEqual(arms[f"{tier}_plus_guardrail"]["false_blocks"], 0)

    def test_routed_cheaper_than_large_only(self):
        arms = evaluate_dataset(n=600, seed=42)["arms"]
        routed = arms["routed_plus_guardrail"]
        large = arms["large_plus_guardrail"]
        self.assertLess(routed["total_cost_units_simulated"],
                        large["total_cost_units_simulated"])
        self.assertLess(routed["avg_memory_gb"], large["avg_memory_gb"])
        self.assertGreater(routed["routine_share_on_compressed_tier"], 0.5)
        # Honest tradeoff: large-only recovers a few more in this sim.
        self.assertGreaterEqual(large["recovered_simulated"],
                                routed["recovered_simulated"])

    def test_ablation_shows_load_bearing_checks(self):
        a = ablation(n=600, seed=42)
        self.assertEqual(a["full_guardrail_false_passes"], 0)
        self.assertGreater(a["checks"]["status_reconciliation"]["delta_false_passes"], 0)
        self.assertGreater(a["checks"]["consent_mandate"]["delta_false_passes"], 0)
        self.assertGreater(a["checks"]["not_already_recovered"]["delta_false_passes"], 0)
        # Redundant pair: each alone has zero delta, documented as backup.
        self.assertEqual(a["checks"]["retryable_code"]["delta_false_passes"], 0)
        self.assertEqual(a["checks"]["risk_threshold"]["delta_false_passes"], 0)

    def test_sensitivity_guardrail_holds(self):
        s = sensitivity(n=600, seed=42)
        for row in s["rows"].values():
            self.assertLess(row["routed_plus_guardrail_false_passes"],
                            row["routed_no_guardrail_false_passes"])


if __name__ == "__main__":
    unittest.main()
