import unittest

from threading import Event
from time import monotonic, sleep

from agent_core.async_monitor import (
    AsyncMonitor,
    DiagnosisRequest,
    DiagnosisResult
)

from agent_core.diagnosis_guard import (
    validate_diagnosis,
    CHEESE
)


def positive_prediction():

    return {
        "failure_type": "goal_regression",
        "regressed_goals": [CHEESE],
        "decision": "record_pending_recovery"
    }


def wait_until(fn, timeout=3):

    deadline = monotonic() + timeout

    while monotonic() < deadline:

        if fn():
            return True

        sleep(0.005)

    return False


def submit(monitor, step):

    return monitor.submit(
        episode_id="ep01",
        observation_step=step,
        anchor_step=0,
        anchor_version=1,
        policy_generation=0,
        images=("a", "b", "c", "d")
    )


class TestAsyncMonitor(unittest.TestCase):

    def test_latest_only_queue(self):

        entered = Event()
        release = Event()

        executed = []

        def infer(req):

            executed.append(req.observation_step)

            if req.observation_step == 5:

                entered.set()
                assert release.wait(3)

            return positive_prediction()

        m = AsyncMonitor(infer)

        try:

            submit(m, 5)

            self.assertTrue(entered.wait(3))

            submit(m, 10)
            submit(m, 15)
            submit(m, 20)

            release.set()

            self.assertTrue(wait_until(
                lambda: m.stats()["completed"] == 2
            ))

            self.assertEqual(executed, [5, 20])

            self.assertEqual(
                m.stats()["replaced"], 2
            )

        finally:

            release.set()
            m.close()

    def test_nonblocking_submit(self):

        entered = Event()
        release = Event()

        def infer(req):

            entered.set()
            release.wait(3)

            return positive_prediction()

        m = AsyncMonitor(infer)

        try:

            submit(m, 5)

            self.assertTrue(entered.wait(3))

            start = monotonic()

            submit(m, 10)

            self.assertLess(
                monotonic() - start, 0.2
            )

            self.assertEqual(m.poll(), [])

        finally:

            release.set()
            m.close()

    def test_pause_cancels_waiting_request(self):

        entered = Event()
        release = Event()

        def infer(req):

            entered.set()
            release.wait(3)

            return positive_prediction()

        m = AsyncMonitor(infer)

        try:

            submit(m, 5)

            self.assertTrue(entered.wait(3))

            submit(m, 10)

            m.pause()

            self.assertIsNone(submit(m, 15))

            self.assertFalse(
                m.stats()["pending"]
            )

            self.assertEqual(
                m.stats()["cancelled"], 1
            )

            release.set()

            self.assertTrue(wait_until(
                lambda: m.stats()["completed"] == 1
            ))

        finally:

            release.set()
            m.close()

    def test_inference_error(self):

        def infer(req):

            raise RuntimeError("mock VLM failure")

        m = AsyncMonitor(infer)

        try:

            submit(m, 5)

            self.assertTrue(wait_until(
                lambda: m.stats()["completed"] == 1
            ))

            results = m.poll()

            self.assertEqual(len(results), 1)

            self.assertIsNotNone(results[0].error)

            self.assertEqual(
                m.stats()["errors"], 1
            )

        finally:

            m.close()


class TestDiagnosisGuard(unittest.TestCase):

    def result(self):

        req = DiagnosisRequest(
            request_id=1,
            episode_id="ep01",
            observation_step=145,
            anchor_step=135,
            anchor_version=1,
            policy_generation=0,
            images=(),
            submitted_at=0.0
        )

        return DiagnosisResult(
            request=req,
            prediction=positive_prediction(),
            started_at=0.0,
            finished_at=3.3
        )

    def check(self, **kwargs):

        config = {
            "episode_id": "ep01",
            "current_step": 180,
            "anchor_version": 1,
            "policy_generation": 0,
            "current_predicates": [False, False],
            "recovery_used": False
        }

        config.update(kwargs)

        return validate_diagnosis(
            self.result(),
            **config
        )

    def test_valid_pending(self):

        self.assertTrue(
            self.check().accepted
        )

    def test_valid_after_long_delay(self):

        self.assertTrue(
            self.check(current_step=250).accepted
        )

    def test_stale_episode(self):

        self.assertEqual(
            self.check(
                episode_id="ep02"
            ).reason,
            "stale_episode"
        )

    def test_stale_anchor(self):

        self.assertEqual(
            self.check(
                anchor_version=2
            ).reason,
            "stale_anchor"
        )

    def test_stale_policy_generation(self):

        self.assertEqual(
            self.check(
                policy_generation=1
            ).reason,
            "stale_policy_generation"
        )

    def test_natural_recovery(self):

        self.assertEqual(
            self.check(
                current_predicates=[True, False]
            ).reason,
            "goal_already_restored"
        )

    def test_duplicate_recovery(self):

        self.assertEqual(
            self.check(
                recovery_used=True
            ).reason,
            "recovery_already_used"
        )


if __name__ == "__main__":

    unittest.main()
