import json
from pathlib import Path
from collections import Counter

ROOT = Path("results")

OUT = Path("data/agent_failure_v1")
OUT.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "train": [
        ROOT / "day15/collection_smoke",
        ROOT / "day15/collection_train"
    ],
    "dev": [
        ROOT / "day17/dev_snapshots"
    ]
}

OBJECTS = ["cream cheese box", "butter"]

GOALS = [
    "cream cheese box in basket",
    "butter in basket"
]

TASK = (
    "put both the cream cheese box "
    "and the butter in the basket"
)

SYSTEM = (
    "You are a robot manipulation state verifier. "
    "Distinguish target objects and spatial relations. "
    "Return only the requested JSON."
)


def images(frame, prefix):

    assert len(frame["images"]) == 2

    parts = []

    for view, path in zip(
        ["main camera", "wrist camera"],
        frame["images"]
    ):

        assert Path(path).is_file(), path

        parts.extend([
            {
                "type": "text",
                "text": f"{prefix} — {view}"
            },
            {
                "type": "image",
                "image": path
            }
        ])

    return parts


def change_name(a, b):

    if not a and b:
        return "became_satisfied"

    if a and not b:
        return "became_unsatisfied"

    return (
        "unchanged_satisfied"
        if a else "unchanged_unsatisfied"
    )


all_rows = {}
split_ids = {}

for split, roots in SOURCES.items():

    rows = []
    episode_ids = set()

    def emit(eid, suffix, kind, content,
             question, answer, metadata):

        episode_id = (
            f"rollout|libero_10|task_01|init_{eid:02d}"
        )

        rows.append({
            "id": f"{episode_id}|{suffix}",
            "episode_id": episode_id,
            "type": kind,
            "split": split,
            "suite": "libero_10",
            "task": "task_01",
            "source": "controlled_perturbation",
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM
                },
                {
                    "role": "user",
                    "content": content + [{
                        "type": "text",
                        "text": question
                    }]
                },
                {
                    "role": "assistant",
                    "content": json.dumps(answer)
                }
            ],
            "metadata": metadata
        })

    def spatial(eid, frame, tag):

        values = frame["predicates"]

        for i, obj in enumerate(OBJECTS):

            question = (
                f"Is the {obj} in the basket? "
                "Return object, target, relation, satisfied."
            )

            emit(
                eid,
                f"{tag}_spatial_{i}",
                "spatial_vqa",
                images(frame, "Current observation"),
                question,
                {
                    "object": obj,
                    "target": "basket",
                    "relation": "in",
                    "satisfied": bool(values[i])
                },
                {
                    "step": frame["step"],
                    "goal_index": i,
                    "label": bool(values[i]),
                    "contrastive": values[0] != values[1],
                    "contrastive_group": (
                        f"rollout_{eid}_{tag}"
                        if values[0] != values[1]
                        else None
                    )
                }
            )

    def pair(eid, previous, current, tag):

        a = previous["predicates"]
        b = current["predicates"]

        assert len(a) == len(b) == 2

        content = (
            images(previous, "Earlier observation")
            + images(current, "Current observation")
        )

        for i, goal in enumerate(GOALS):

            change = change_name(a[i], b[i])

            question = (
                "Compare the earlier and current observations. "
                f"Target relation: {goal}. "
                "Return previous_satisfied, "
                "current_satisfied, and change."
            )

            emit(
                eid,
                f"{tag}_temporal_{i}",
                "temporal_judge",
                content,
                question,
                {
                    "previous_satisfied": bool(a[i]),
                    "current_satisfied": bool(b[i]),
                    "change": change
                },
                {
                    "goal_index": i,
                    "change": change,
                    "previous_step": previous["step"],
                    "current_step": current["step"]
                }
            )

        completed = [
            g for g, v in zip(GOALS, b) if v
        ]

        remaining = [
            g for g, v in zip(GOALS, b) if not v
        ]

        newly_satisfied = [
            g for g, x, y in zip(GOALS, a, b)
            if not x and y
        ]

        regressed = [
            g for g, x, y in zip(GOALS, a, b)
            if x and not y
        ]

        question = (
            f"Task: {TASK}\n"
            f"Target relations: {'; '.join(GOALS)}.\n"
            "Compare the earlier and current state. "
            "Return newly_satisfied, regressed, "
            "completed_goals, remaining_goals, "
            "reasoning, and decision."
        )

        emit(
            eid,
            f"{tag}_memory",
            "memory_cot",
            content,
            question,
            {
                "newly_satisfied": newly_satisfied,
                "regressed": regressed,
                "completed_goals": completed,
                "remaining_goals": remaining,
                "reasoning": (
                    "Satisfied goals: "
                    + ("; ".join(completed) or "none")
                    + ". Unsatisfied goals: "
                    + ("; ".join(remaining) or "none")
                    + "."
                ),
                "decision": (
                    "verify_task_completion"
                    if not remaining
                    else "continue_monitoring"
                )
            },
            {
                "previous_step": previous["step"],
                "current_step": current["step"],
                "regression": bool(regressed)
            }
        )

        # Diagnose the observed endpoint change.
        # Do not claim unobserved failure causes.
        diagnosis = {
            "failure_type": (
                "goal_regression"
                if regressed
                else "no_observed_regression"
            ),
            "regressed_goals": regressed,
            "reasoning": (
                "A previously satisfied relation "
                "is no longer satisfied."
                if regressed else
                "No satisfied-to-unsatisfied relation "
                "is observed between the two observations."
            ),
            "decision": (
                "record_pending_recovery"
                if regressed
                else "continue_monitoring"
            )
        }

        emit(
            eid,
            f"{tag}_failure",
            "failure_diagnosis",
            content,
            (
                f"Task: {TASK}\n"
                f"Target relations: {'; '.join(GOALS)}.\n"
                "Determine whether any previously satisfied "
                "goal is no longer satisfied. "
                "Return failure_type, regressed_goals, "
                "reasoning, and decision."
            ),
            diagnosis,
            {
                "regression": bool(regressed),
                "previous_step": previous["step"],
                "current_step": current["step"]
            }
        )

    for root in roots:

        for path in sorted(
            root.glob("episode_*/trajectory.json")
        ):

            data = json.loads(path.read_text())
            s = data["summary"]

            if not s["injection_valid"]:
                continue

            eid = s["init_state_id"]

            assert eid not in episode_ids
            episode_ids.add(eid)

            frames = data["frames"]

            before = next(
                f for f in frames
                if f["tag"] == "before_perturbation"
            )

            after = next(
                f for f in frames
                if f["tag"] == "after_perturbation"
            )

            assert before["predicates"] == [True, False]
            assert after["predicates"] == [False, False]

            spatial(eid, before, "before")
            spatial(eid, after, "after")

            pair(eid, before, after, "regression")

            # Normal pre-intervention control example.
            controls = [
                f for f in frames
                if f["tag"] == "regular"
                and f["step"] < before["step"]
                and f["predicates"] == before["predicates"]
            ]

            if controls:

                previous = controls[-1]

                pair(
                    eid, previous, before,
                    "no_regression_control"
                )

            # Add a later task-stage observation.
            stage_frames = [
                f for f in frames
                if f["step"] > after["step"]
                and f["predicates"] == [False, True]
            ]

            if stage_frames:

                stage = stage_frames[0]

                spatial(eid, stage, "stage")

                pair(
                    eid, after, stage,
                    "stage_progress"
                )

                # Avoid treating truncated dev snapshot
                # collection as a completed recovery rollout.
                if (
                    split == "train"
                    and s["recovery_success"]
                ):

                    final = next(
                        f for f in reversed(frames)
                        if f["tag"] == "final"
                    )

                    assert final["predicates"] == [True, True]

                    spatial(eid, final, "recovered")

                    pair(
                        eid, stage, final,
                        "recovery_progress"
                    )

    assert len({r["id"] for r in rows}) == len(rows)

    all_rows[split] = rows
    split_ids[split] = episode_ids

assert not (
    split_ids["train"] & split_ids["dev"]
)

assert all(
    5 <= i <= 24
    for i in split_ids["train"]
)

assert all(
    25 <= i <= 34
    for i in split_ids["dev"]
)

for split, rows in all_rows.items():

    with (OUT / f"{split}.jsonl").open("w") as f:

        for row in rows:
            f.write(json.dumps(row) + "\n")

    print(f"\n========== {split.upper()} ==========")

    print("Episodes:", len(split_ids[split]))
    print("Samples:", len(rows))

    print("Types:", dict(Counter(
        r["type"] for r in rows
    )))

    print("Temporal:", dict(Counter(
        r["metadata"]["change"]
        for r in rows
        if r["type"] == "temporal_judge"
    )))

    print("Failure diagnosis:", dict(Counter(
        str(r["metadata"]["regression"])
        for r in rows
        if r["type"] == "failure_diagnosis"
    )))

(OUT / "split_manifest.json").write_text(
    json.dumps({
        split: sorted(ids)
        for split, ids in split_ids.items()
    }, indent=2)
)

print("\nPASS: Failure dataset generated")
print("PASS: No rollout initial-state leakage")
