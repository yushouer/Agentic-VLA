import copy
import json
from pathlib import Path
from collections import Counter

OUT = Path("results/day24")
OUT.mkdir(parents=True, exist_ok=True)

train = [
    json.loads(x)
    for x in Path(
        "data/agent_sft_v3/train.jsonl"
    ).read_text().splitlines()
    if x.strip()
]

GOALS = [
    "cream cheese box in basket",
    "butter in basket"
]

templates = {}

for r in train:

    if r["source"] != "controlled_perturbation":
        continue

    if r["type"] == "temporal_judge":

        i = r["metadata"]["goal_index"]
        templates.setdefault(f"temporal_{i}", r)

    elif r["type"] == "failure_diagnosis":

        templates.setdefault("failure", r)

assert len(templates) == 3

sources = {
    "diagnostic": Path("results/day13/full_retry"),
    "dev": Path("results/day17/dev_snapshots")
}

def change(a, b):

    if not a and b:
        return "became_satisfied"

    if a and not b:
        return "became_unsatisfied"

    return (
        "unchanged_satisfied"
        if a else "unchanged_unsatisfied"
    )

rows = []
episodes = []

for source, root in sources.items():

    paths = sorted(
        root.glob("episode_*/trajectory.json")
    )

    assert paths, root

    for path in paths:

        data = json.loads(path.read_text())

        eid = data["summary"]["init_state_id"]

        frames = sorted(
            [
                f for f in data["frames"]
                if f["tag"] == "regular"
            ],
            key=lambda f: f["step"]
        )

        selected = []

        for f in frames:

            if (
                not selected
                or f["step"] - selected[-1]["step"] >= 5
            ):
                selected.append(f)

        if len(selected) < 2:
            continue

        episode_id = f"shadow|{source}|init_{eid:02d}"

        episodes.append(episode_id)

        for previous, current in zip(
            selected[:-1], selected[1:]
        ):

            a = previous["predicates"]
            b = current["predicates"]

            regressed = [
                g for g, x, y in zip(GOALS, a, b)
                if x and not y
            ]

            answers = {
                f"temporal_{i}": {
                    "previous_satisfied": bool(a[i]),
                    "current_satisfied": bool(b[i]),
                    "change": change(a[i], b[i])
                }
                for i in range(2)
            }

            answers["failure"] = {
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
                    if regressed else "continue_monitoring"
                )
            }

            paths = previous["images"] + current["images"]

            assert len(paths) == 4
            assert all(Path(p).is_file() for p in paths)

            for kind, answer in [("failure", answers["failure"])]:

                row = copy.deepcopy(templates[kind])

                row["id"] = (
                    f"{episode_id}|{current['step']}|{kind}"
                )

                row["episode_id"] = episode_id
                row["split"] = "dev"

                parts = [
                    item
                    for item in row["messages"][1]["content"]
                    if item["type"] == "image"
                ]

                assert len(parts) == 4

                for part, image in zip(parts, paths):
                    part["image"] = image

                row["messages"][-1]["content"] = (
                    json.dumps(answer)
                )

                row["metadata"] = {
                    "shadow_source": source,
                    "kind": kind,
                    "init_state_id": eid,
                    "previous_step": previous["step"],
                    "current_step": current["step"],
                    "gt_previous": a,
                    "gt_current": b
                }

                rows.append(row)

assert len({r["id"] for r in rows}) == len(rows)

with (OUT / "shadow_dense_panel.jsonl").open("w") as f:

    for r in rows:
        f.write(json.dumps(r) + "\n")

print("========== SHADOW REPLAY PANEL ==========")

print("Episodes:", len(episodes))
print("Observation pairs:", len(rows))
print("Inference requests:", len(rows))

print("Types:", dict(Counter(
    r["type"] for r in rows
)))

print("Sources:", dict(Counter(
    r["metadata"]["shadow_source"]
    for r in rows
)))

print("PASS: Fixed-interval observation sampling")
