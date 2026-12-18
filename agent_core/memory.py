from collections import deque
from dataclasses import dataclass, asdict


@dataclass
class PredicateState:
    status: str = "UNKNOWN"

    # Historical confirmed state, not current truth.
    last_confirmed: bool | None = None

    true_count: int = 0
    false_count: int = 0

    regression_pending: bool = False


class FastMemory:

    def __init__(self, capacity=8):
        self.buffer = deque(maxlen=capacity)

    def append(self, step, plan_version, observation):
        self.buffer.append({
            "step": step,
            "plan_version": plan_version,
            "observation": observation
        })

    def recent(self, n=4):
        return list(self.buffer)[-n:] if n > 0 else []

    def clear(self):
        self.buffer.clear()


class SlowMemory:

    def __init__(
        self,
        goals,
        confirm_true=3,
        confirm_false=3,
        max_gap=40
    ):

        assert goals
        assert len(set(goals)) == len(goals)
        assert confirm_true > 0
        assert confirm_false > 0
        assert max_gap > 0

        self.states = {
            goal: PredicateState()
            for goal in goals
        }

        self.confirm_true = confirm_true
        self.confirm_false = confirm_false
        self.max_gap = max_gap

        self.plan_version = 0
        self.last_step = -1
        self.events = []

    def reset_evidence(self):

        for state in self.states.values():

            state.status = "UNKNOWN"
            state.true_count = 0
            state.false_count = 0

    def set_plan_version(self, version):

        assert version > self.plan_version

        self.plan_version = version

        # Preserve history, discard old confirmation streaks.
        self.reset_evidence()

    def observe(self, step, plan_version, judgments):

        # Reject stale asynchronous inference results.
        if plan_version != self.plan_version:
            return {"accepted": False, "reason": "old_plan"}

        # Reject duplicate or out-of-order observations.
        if step <= self.last_step:
            return {"accepted": False, "reason": "old_step"}

        assert set(judgments).issubset(self.states)

        assert all(
            value is None or type(value) is bool
            for value in judgments.values()
        )

        if (
            self.last_step >= 0
            and step - self.last_step > self.max_gap
        ):
            self.reset_evidence()

        self.last_step = step

        new_events = []

        for goal, state in self.states.items():

            value = judgments.get(goal)

            if value is None:

                state.status = "UNKNOWN"
                state.true_count = 0
                state.false_count = 0

                continue

            if value is True:

                state.true_count += 1
                state.false_count = 0

                if state.true_count >= self.confirm_true:

                    if state.last_confirmed is not True:

                        event_type = (
                            "recovered"
                            if state.regression_pending
                            else "confirmed"
                        )

                        new_events.append({
                            "step": step,
                            "goal": goal,
                            "event": event_type,
                            "plan_version": plan_version
                        })

                    state.status = "CONFIRMED_SATISFIED"
                    state.last_confirmed = True
                    state.regression_pending = False

                else:
                    state.status = "CANDIDATE_SATISFIED"

            else:

                state.false_count += 1
                state.true_count = 0

                if state.false_count >= self.confirm_false:

                    if state.last_confirmed is True:

                        state.regression_pending = True

                        new_events.append({
                            "step": step,
                            "goal": goal,
                            "event": "regressed",
                            "plan_version": plan_version
                        })

                    state.last_confirmed = False

                    state.status = (
                        "REGRESSED"
                        if state.regression_pending
                        else "UNSATISFIED"
                    )

                else:

                    state.status = (
                        "SUSPECTED_REGRESSION"
                        if state.last_confirmed is True
                        else "CANDIDATE_UNSATISFIED"
                    )

        self.events.extend(new_events)

        return {
            "accepted": True,
            "events": new_events
        }

    def can_verify_completion(self, current_step):

        if self.last_step < 0:
            return False

        if not (
            0 <= current_step - self.last_step <= self.max_gap
        ):
            return False

        return all(
            state.status == "CONFIRMED_SATISFIED"
            for state in self.states.values()
        )

    def summary(self):

        return {
            "plan_version": self.plan_version,
            "last_step": self.last_step,
            "goals": {
                name: asdict(state)
                for name, state in self.states.items()
            }
        }
