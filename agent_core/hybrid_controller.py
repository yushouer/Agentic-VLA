import numpy as np

from agent_core.memory import FastMemory, SlowMemory
from agent_core.recovery_planner import RecoveryPlanner
from agent_core.async_monitor import AsyncMonitor
from agent_core.diagnosis_guard import validate_diagnosis

from agent_core.failure_client import FailureClient


CHEESE = "cream cheese box in basket"
BUTTER = "butter in basket"

GOALS = [CHEESE, BUTTER]


class HybridPlanner(RecoveryPlanner):

    def __init__(self, oracle=True, **kwargs):

        super().__init__(**kwargs)

        self.oracle = oracle

    def observe(self, step, values):

        if self.oracle:

            return super().observe(step, values)

        # Hybrid mode:
        # predicates update physical state only.
        # They cannot create pending recovery.

        self.previous_state = tuple(
            bool(v) for v in values
        )

        assert len(self.previous_state) == 2

    def record_regression(self, step, observation_step):

        if self.pending_recovery or self.recovery_used:
            return False

        self.pending_recovery = True
        self.restored_streak = 0
        self.ready_streak = 0

        self.events.append({
            "step": int(step),
            "event": "goal_regression",
            "goal": CHEESE,
            "source": "vlm",
            "observation_step": int(observation_step)
        })

        return True


def extract_image_pair(wire):

    candidates = []

    def visit(value, name=""):

        if isinstance(value, dict):

            for key, item in value.items():
                visit(item, name + "/" + str(key))

        elif isinstance(value, np.ndarray):

            if value.shape == (224, 224, 3):

                assert value.dtype == np.uint8

                candidates.append((name, value))

    visit(wire)

    wrist = [
        value for name, value in candidates
        if "wrist" in name.lower()
    ]

    main = [
        value for name, value in candidates
        if "wrist" not in name.lower()
    ]

    assert len(main) == 1 and len(wrist) == 1, [
        name for name, _ in candidates
    ]

    result = []

    for image in [main[0], wrist[0]]:

        image = np.array(image, copy=True)

        # Avoid mutable observation buffers being
        # modified while asynchronous inference runs.
        image.setflags(write=False)

        result.append(image)

    return tuple(result)


class HybridController:

    def __init__(
        self,
        episode_id,
        planner,
        infer_fn=None,
        monitor_interval=5,
        max_anchor_age=20
    ):

        assert not planner.oracle

        self.episode_id = str(episode_id)
        self.planner = planner

        self.fast = FastMemory(capacity=8)

        self.slow = SlowMemory(
            GOALS,
            confirm_true=3,
            confirm_false=3,
            max_gap=40
        )

        self.monitor = AsyncMonitor(
            infer_fn if infer_fn is not None
            else FailureClient()
        )

        self.interval = monitor_interval
        self.max_anchor_age = max_anchor_age

        self.anchor = None
        self.anchor_version = 0
        self.policy_generation = 0

        self.in_confirmed_run = False

        self.anchor_writes = 0
        self.anchor_epochs = 0

        self.diagnosis_events = []

    def tick(self, step, predicates, wire_fn):

        values = [bool(v) for v in predicates]

        # 1. Consume results without blocking.
        for result in self.monitor.poll():

            verdict = validate_diagnosis(
                result=result,
                episode_id=self.episode_id,
                current_step=step,
                anchor_version=self.anchor_version,
                policy_generation=self.policy_generation,
                current_predicates=values,
                recovery_used=self.planner.recovery_used
            )

            accepted = False

            if verdict.accepted:

                accepted = self.planner.record_regression(
                    step,
                    result.request.observation_step
                )

                if accepted:
                    self.monitor.pause()

            record = {
                "request_id": result.request.request_id,
                "observation_step":
                    result.request.observation_step,
                "anchor_step":
                    result.request.anchor_step,
                "received_step": int(step),
                "delay_steps": int(
                    step -
                    result.request.observation_step
                ),
                "inference_sec": result.inference_sec,
                "total_sec": result.total_sec,
                "accepted": accepted,
                "guard_reason": verdict.reason,
                "prediction": result.prediction,
                "error": result.error
            }

            self.diagnosis_events.append(record)

            print(
                "ASYNC DIAGNOSIS:",
                record,
                flush=True
            )

        # Resume only if pending recovery has cleared
        # naturally and no recovery skill has been used.
        if (
            not self.planner.pending_recovery
            and not self.planner.recovery_used
            and not self.monitor.stats()["accepting"]
        ):

            self.monitor.resume()

        # 2. Update oracle-assisted physical memory.
        # Its internally generated regression events
        # are NOT forwarded to the RecoveryPlanner.
        self.slow.observe(
            step,
            self.policy_generation,
            dict(zip(GOALS, values))
        )

        images = None

        def get_images():

            nonlocal images

            if images is None:

                images = extract_image_pair(
                    wire_fn()
                )

            return images

        # 3. Fast Memory and fixed-cadence monitoring.
        if step % self.interval == 0:

            pair = get_images()

            self.fast.append(
                step,
                self.policy_generation,
                {"images": pair}
            )

            if (
                self.anchor is not None
                and not self.planner.pending_recovery
                and not self.planner.recovery_used
            ):

                age = step - self.anchor["step"]

                if 0 < age <= self.max_anchor_age:

                    request_id = self.monitor.submit(
                        episode_id=self.episode_id,
                        observation_step=step,
                        anchor_step=self.anchor["step"],
                        anchor_version=self.anchor_version,
                        policy_generation=
                            self.policy_generation,
                        images=(
                            self.anchor["images"]
                            + pair
                        )
                    )

                    if request_id is not None:

                        print("ASYNC SUBMIT:", {
                            "id": request_id,
                            "step": step,
                            "anchor_age": age
                        }, flush=True)

        # 4. Update anchor AFTER submitting the request.
        # This ensures comparison against past images.
        confirmed = (
            self.slow.states[CHEESE].status
            == "CONFIRMED_SATISFIED"
        )

        if not values[0]:

            self.in_confirmed_run = False

        if confirmed and values[0]:

            if not self.in_confirmed_run:

                self.anchor_version += 1
                self.anchor_epochs += 1

                self.in_confirmed_run = True

            self.anchor = {
                "step": int(step),
                "images": get_images()
            }

            self.anchor_writes += 1

    def on_switch(self):

        self.policy_generation += 1

        self.slow.set_plan_version(
            self.policy_generation
        )

        self.monitor.pause()

    def finish(self):

        self.monitor.pause()

        joined = self.monitor.close(timeout=60)

        # Results arriving after terminal state
        # cannot affect the completed episode.
        terminal_results = self.monitor.poll()

        return {
            "anchor_writes": self.anchor_writes,
            "anchor_epochs": self.anchor_epochs,
            "policy_generation": self.policy_generation,
            "worker_joined": joined,
            "terminal_results_discarded":
                len(terminal_results),
            "monitor": self.monitor.stats(),
            "diagnosis_events": self.diagnosis_events,
            "slow_memory": self.slow.summary()
        }
