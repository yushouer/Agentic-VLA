import unittest

from agent_core.recovery_planner import RecoveryPlanner


class TestRecoveryPlanner(unittest.TestCase):

    def test_initial_unsatisfied_is_not_failure(self):

        p = RecoveryPlanner()

        p.decide(0, [False, False])

        self.assertFalse(p.pending_recovery)
        self.assertEqual(p.active_policy, "base")

    def test_regression_detection(self):

        p = RecoveryPlanner()

        p.decide(0, [True, False])
        p.decide(1, [False, False])

        self.assertTrue(p.pending_recovery)

    def test_pending_memory_persistence(self):

        p = RecoveryPlanner()

        p.decide(0, [True, False])
        p.decide(1, [False, False])

        for step in range(2, 100):

            self.assertEqual(
                p.decide(step, [False, False]),
                "base"
            )

        self.assertTrue(p.pending_recovery)

    def test_stage_aware_dispatch(self):

        p = RecoveryPlanner(stable_steps=5)

        p.decide(0, [True, False])
        p.decide(1, [False, False])

        for step in range(2, 6):

            self.assertEqual(
                p.decide(step, [False, True]),
                "base"
            )

        self.assertEqual(
            p.decide(6, [False, True]),
            "recovery"
        )

    def test_no_regression_no_dispatch(self):

        p = RecoveryPlanner()

        for step in range(20):
            p.decide(step, [False, True])

        self.assertFalse(p.recovery_used)

    def test_precondition_loss(self):

        p = RecoveryPlanner(stable_steps=1)

        p.decide(0, [True, False])
        p.decide(1, [False, True])

        self.assertEqual(p.active_policy, "recovery")

        p.decide(2, [False, False])

        self.assertEqual(p.active_policy, "base")

    def test_no_repeated_dispatch(self):

        p = RecoveryPlanner(stable_steps=1)

        p.decide(0, [True, False])
        p.decide(1, [False, True])
        p.decide(2, [False, False])
        p.decide(3, [False, True])

        self.assertEqual(p.active_policy, "base")

    def test_natural_recovery_clears_pending(self):

        p = RecoveryPlanner(stable_steps=5)

        p.decide(0, [True, False])
        p.decide(1, [False, False])

        for step in range(2, 7):
            p.decide(step, [True, False])

        self.assertFalse(p.pending_recovery)

    def test_baseline_never_switches(self):

        p = RecoveryPlanner(
            enabled=False,
            stable_steps=1
        )

        p.decide(0, [True, False])
        p.decide(1, [False, True])

        self.assertEqual(p.active_policy, "base")
        self.assertFalse(p.recovery_used)


if __name__ == "__main__":
    unittest.main()
