import unittest

from decision_stability import DecisionStability


class DecisionStabilityTests(unittest.TestCase):
    def setUp(self):
        self.tracker = DecisionStability()

    def confirm(self, value=True, start=0):
        return [self.tracker.update(value, start + t) for t in (0, 125, 250)][-1]

    def test_warmup_needs_both_three_samples_and_elapsed_time(self):
        self.assertIsNone(self.tracker.update(True, 0)["accepted"])
        self.assertIsNone(self.tracker.update(True, 249)["accepted"])
        self.assertTrue(self.tracker.update(True, 250)["accepted"])
        self.tracker.reset()
        for t in (0, 1, 2):
            self.assertEqual(self.tracker.update(True, t)["state"], "pending")

    def test_contrary_verdict_hides_accept_immediately_then_needs_switch_dwell(self):
        self.assertTrue(self.confirm()["accepted"])
        self.assertIsNone(self.tracker.update(False, 300)["accepted"])
        self.assertIsNone(self.tracker.update(False, 550)["accepted"])
        self.assertIsNone(self.tracker.update(False, 599)["accepted"])
        self.assertFalse(self.tracker.update(False, 600)["accepted"])

    def test_single_outlier_never_becomes_reject_and_restarts_original_evidence(self):
        self.confirm()
        self.assertIsNone(self.tracker.update(False, 300)["accepted"])
        self.assertIsNone(self.tracker.update(True, 350)["accepted"])
        self.assertIsNone(self.tracker.update(True, 475)["accepted"])
        self.assertTrue(self.tracker.update(True, 600)["accepted"])

    def test_invalid_or_missing_result_requires_fresh_warmup(self):
        for accepted, valid in ((True, False), (None, True), (1, True)):
            self.tracker.reset()
            self.confirm()
            self.assertEqual(self.tracker.update(accepted, 300, valid=valid)["state"], "unavailable")
            self.assertIsNone(self.tracker.update(True, 350)["accepted"])
            self.assertIsNone(self.tracker.update(True, 475)["accepted"])
            self.assertTrue(self.tracker.update(True, 600)["accepted"])

    def test_gap_over_limit_restarts_evidence_even_for_previously_stable_accept(self):
        self.confirm()
        self.assertIsNone(self.tracker.update(True, 751)["accepted"])
        self.assertIsNone(self.tracker.update(True, 876)["accepted"])
        self.assertTrue(self.tracker.update(True, 1001)["accepted"])
        self.tracker.reset()
        for timestamp in (0, 501, 1002, 1503):
            self.assertIsNone(self.tracker.update(True, timestamp)["accepted"])

    def test_context_change_reset_and_nonmonotonic_time_cannot_reuse_accept(self):
        self.confirm()
        self.assertIsNone(self.tracker.update(True, 300, context="new model")["accepted"])
        self.tracker.update(True, 425, context="new model")
        self.assertTrue(self.tracker.update(True, 550, context="new model")["accepted"])
        self.assertIsNone(self.tracker.update(True, 550, context="new model")["accepted"])
        self.assertIsNone(self.tracker.update(True, 500, context="new model")["accepted"])

    def test_window_is_bounded_and_returned_metadata_is_independent(self):
        first = self.tracker.update(True, 0)
        for timestamp in range(125, 5001, 125):
            latest = self.tracker.update(True, timestamp)
        self.assertTrue(latest["accepted"])
        self.assertLessEqual(latest["elapsed_ms"], 1500)
        self.assertLessEqual(latest["sample_count"], 13)
        self.assertEqual(first["state"], "pending")


if __name__ == "__main__":
    unittest.main()
