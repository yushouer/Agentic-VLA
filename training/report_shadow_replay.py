import json
from pathlib import Path
from collections import defaultdict, Counter

path = Path(
    "results/day23/shadow_evaluations/"
    "v3_300_shadow_full.jsonl"
)

rows = [
    json.loads(x)
    for x in path.read_text().splitlines()
    if x.strip()
]

episodes = defaultdict(
    lambda: defaultdict(dict)
)

for r in rows:

    m = r["metadata"]

    episodes[r["episode_id"]][
        m["current_step"]
    ][m["kind"]] = r

stats = defaultdict(Counter)

CHEESE = "cream cheese box in basket"

def current_state(row):

    p = row["prediction"] or {}

    a = p.get("previous_satisfied")
    b = p.get("current_satisfied")

    if type(a) is not bool or type(b) is not bool:
        return None

    expected = {
        (True, True): "unchanged_satisfied",
        (False, False): "unchanged_unsatisfied",
        (False, True): "became_satisfied",
        (True, False): "became_unsatisfied"
    }[(a, b)]

    if p.get("change") != expected:
        return None

    return b

for eid, timeline in sorted(episodes.items()):

    pending = False
    gt_pending = False

    ready_streak = 0
    cheese_restored_streak = 0

    first_detected = None
    first_gt_regression = None

    first_trigger = None
    first_gt_ready = None

    trigger_correct = None
    event_detected = False

    for step, group in sorted(timeline.items()):

        assert set(group) == {
            "temporal_0",
            "temporal_1",
            "failure"
        }

        failure = group["failure"]
        meta = failure["metadata"]

        s = stats[meta["shadow_source"]]

        p = failure["prediction"] or {}

        predicted_regression = (
            p.get("failure_type") == "goal_regression"
            and p.get("regressed_goals") == [CHEESE]
            and p.get("decision") == "record_pending_recovery"
        )

        a = meta["gt_previous"]
        b = meta["gt_current"]

        gt_regression = bool(a[0] and not b[0])

        s["observation_pairs"] += 1
        s["TP"] += int(
            predicted_regression and gt_regression
        )
        s["FP"] += int(
            predicted_regression and not gt_regression
        )
        s["FN"] += int(
            not predicted_regression and gt_regression
        )
        s["TN"] += int(
            not predicted_regression and not gt_regression
        )

        # Oracle bookkeeping for offline scoring ONLY.
        if gt_regression:

            gt_pending = True

            if first_gt_regression is None:
                first_gt_regression = step

        if b[0]:
            gt_pending = False

        gt_ready = gt_pending and b == [False, True]

        if gt_ready and first_gt_ready is None:
            first_gt_ready = step

        # Learned Agent bookkeeping.
        if predicted_regression:

            pending = True
            cheese_restored_streak = 0

            if first_detected is None:
                first_detected = step

            if gt_regression:
                event_detected = True

        pred = [
            current_state(group["temporal_0"]),
            current_state(group["temporal_1"])
        ]

        s["current_state_correct"] += sum(
            x is y for x, y in zip(pred, b)
        )

        s["unknown_predictions"] += sum(
            x is None for x in pred
        )

        s["joint_state_correct"] += int(pred == b)

        if pending and pred[0] is True:

            cheese_restored_streak += 1

            if cheese_restored_streak >= 2:
                pending = False

        else:
            cheese_restored_streak = 0

        if pending and pred == [False, True]:

            ready_streak += 1

        else:
            ready_streak = 0

        # Simulated policy dispatch.
        # No actual robot action is changed here.
        if ready_streak >= 2 and first_trigger is None:

            first_trigger = step
            trigger_correct = bool(gt_ready)

    s["episodes"] += 1

    s["episodes_with_observed_regression"] += int(
        first_gt_regression is not None
    )

    s["episodes_with_correct_event_detection"] += int(
        event_detected
    )

    s["episodes_with_observed_ready_state"] += int(
        first_gt_ready is not None
    )

    s["dispatches"] += int(
        first_trigger is not None
    )

    s["correct_dispatches"] += int(
        trigger_correct is True
    )

    s["incorrect_dispatches"] += int(
        trigger_correct is False
    )

    print({
        "episode": eid,
        "gt_regression_step": first_gt_regression,
        "first_detected": first_detected,
        "event_detected": event_detected,
        "gt_ready_step": first_gt_ready,
        "simulated_dispatch_step": first_trigger,
        "dispatch_correct": trigger_correct
    })

print("\n========== SHADOW REPLAY RESULTS ==========")

for source, s in stats.items():

    print("\nSOURCE:", source)

    print(dict(s))

    print(
        "Failure Precision:",
        s["TP"] / max(1, s["TP"] + s["FP"])
    )

    print(
        "Failure Recall:",
        s["TP"] / max(1, s["TP"] + s["FN"])
    )

    print(
        "Current state accuracy:",
        s["current_state_correct"]
        / max(1, 2 * s["observation_pairs"])
    )

    print(
        "Joint state accuracy:",
        s["joint_state_correct"]
        / max(1, s["observation_pairs"])
    )
