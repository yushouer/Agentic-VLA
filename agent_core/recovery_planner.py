from dataclasses import dataclass, field


@dataclass
class RecoveryPlanner:

    enabled: bool = True
    stable_steps: int = 5

    previous_state: object = None

    pending_recovery: bool = False

    ready_streak: int = 0
    restored_streak: int = 0

    recovery_used: bool = False
    active_policy: str = "base"

    events: list = field(default_factory=list)
    switches: list = field(default_factory=list)

    def observe(self, step, values):

        state = tuple(bool(v) for v in values)

        assert len(state) == 2

        # Detect a previously satisfied goal becoming
        # unsatisfied.
        if (
            self.previous_state is not None
            and self.previous_state[0]
            and not state[0]
        ):

            self.pending_recovery = True

            self.events.append({
                "step": int(step),
                "event": "goal_regression",
                "goal": "cream_cheese_in_basket"
            })

        self.previous_state = state

    def decide(self, step, values):

        self.observe(step, values)

        cheese, butter = self.previous_state

        # A previously regressed goal has recovered.
        if self.pending_recovery and cheese:

            self.restored_streak += 1

            if self.restored_streak >= self.stable_steps:

                self.pending_recovery = False

                self.events.append({
                    "step": int(step),
                    "event": "pending_recovery_cleared"
                })

        else:
            self.restored_streak = 0

        # The specialized recovery skill is only
        # applicable while butter remains satisfied.
        if self.active_policy == "recovery":

            if not butter:

                self.active_policy = "base"

                self.events.append({
                    "step": int(step),
                    "event": "recovery_precondition_lost"
                })

            return self.active_policy

        # Check the registered recovery preconditions.
        ready = (
            self.pending_recovery
            and not cheese
            and butter
            and not self.recovery_used
        )

        if ready:
            self.ready_streak += 1
        else:
            self.ready_streak = 0

        if (
            self.enabled
            and self.ready_streak >= self.stable_steps
        ):

            self.active_policy = "recovery"
            self.recovery_used = True

            self.events.append({
                "step": int(step),
                "event": "recovery_dispatched",
                "state": [cheese, butter]
            })

        return self.active_policy

    def finalize(self, step, success, values):

        state = tuple(bool(v) for v in values)

        assert len(state) == 2

        self.previous_state = state

        if success:

            assert all(state)

            if self.pending_recovery:

                self.events.append({
                    "step": int(step),
                    "event": "recovery_verified"
                })

            self.pending_recovery = False

        self.terminal_status = (
            "success" if success else "failed"
        )

    def report(self):

        return {
            "enabled": self.enabled,
            "terminal_status": getattr(
                self, "terminal_status", "running"
            ),
            "pending_recovery": self.pending_recovery,
            "recovery_used": self.recovery_used,
            "active_policy": self.active_policy,
            "events": self.events,
            "switches": self.switches
        }
