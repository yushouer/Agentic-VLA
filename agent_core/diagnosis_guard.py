from dataclasses import dataclass


CHEESE = "cream cheese box in basket"
BUTTER = "butter in basket"

KNOWN_GOALS = {
    CHEESE,
    BUTTER
}


@dataclass(frozen=True)
class GuardDecision:

    accepted: bool
    reason: str

    regressed_goals: tuple = ()


def validate_diagnosis(
    result,
    episode_id,
    current_step,
    anchor_version,
    policy_generation,
    current_predicates,
    recovery_used=False
):

    req = result.request

    if result.error is not None:

        return GuardDecision(
            False, "inference_error"
        )

    if req.episode_id != str(episode_id):

        return GuardDecision(
            False, "stale_episode"
        )

    if req.observation_step > current_step:

        return GuardDecision(
            False, "invalid_timestamp"
        )

    if req.anchor_version != anchor_version:

        return GuardDecision(
            False, "stale_anchor"
        )

    if req.policy_generation != policy_generation:

        return GuardDecision(
            False, "stale_policy_generation"
        )

    if recovery_used:

        return GuardDecision(
            False, "recovery_already_used"
        )

    p = result.prediction

    if not isinstance(p, dict):

        return GuardDecision(
            False, "invalid_schema"
        )

    goals = p.get("regressed_goals")

    if (
        not isinstance(goals, list)
        or not all(isinstance(g, str) for g in goals)
        or not set(goals) <= KNOWN_GOALS
        or len(goals) != len(set(goals))
    ):

        return GuardDecision(
            False, "invalid_goals"
        )

    if not goals:

        valid = (
            p.get("failure_type") ==
                "no_observed_regression"
            and p.get("decision") ==
                "continue_monitoring"
        )

        return GuardDecision(
            False,
            "no_regression" if valid
            else "invalid_schema"
        )

    if (
        p.get("failure_type") != "goal_regression"
        or p.get("decision") !=
            "record_pending_recovery"
    ):

        return GuardDecision(
            False, "invalid_schema"
        )

    # This recovery skill supports cheese only.
    if goals != [CHEESE]:

        return GuardDecision(
            False, "unsupported_recovery_goal"
        )

    cheese, butter = [
        bool(v) for v in current_predicates
    ]

    # Oracle-assisted current-state verification.
    # It rejects obsolete failures, but cannot create
    # a failure event by itself.
    if cheese:

        return GuardDecision(
            False, "goal_already_restored"
        )

    return GuardDecision(
        True,
        "valid_pending_recovery",
        (CHEESE,)
    )
