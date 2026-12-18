import copy
import json
from pathlib import Path
from collections import defaultdict, Counter

SOURCE = Path(
    "results/day24/shadow_dense_dev.jsonl"
)

OUT = Path(
    "results/day27/anchor_panel.jsonl"
)

rows = [
    json.loads(line)
    for line in SOURCE.read_text().splitlines()
    if line.strip()
]

assert len(rows) == 518

GOALS = [
    "cream cheese box in basket",
    "butter in basket"
]

episodes = defaultdict(list)

for r in rows:
    episodes[r["episode_id"]].append(r)

assert len(episodes) == 10

def get_images(row):

    images = [
        x["image"]
        for x in row["messages"][1]["content"]
        if x["type"] == "image"
    ]

    assert len(images) == 4

    return images

result = []
stats = []

for eid, group in sorted(episodes.items()):

    group.sort(
        key=lambda r: r["metadata"]["current_step"]
    )

    anchor = None
    anchor_updates = 0
    requests = 0
    positive_requests = 0

    for i, row in enumerate(group):

        m = row["metadata"]

        previous = m["gt_previous"]
        current = m["gt_current"]

        images = get_images(row)

        # Update anchor from an observation that
        # occurred BEFORE the current observation.
        if previous[0]:

            anchor = {
                "step": m["previous_step"],
                "predicates": list(previous),
                "images": images[:2]
            }

            anchor_updates += 1

        # Fixed request cadence.
        # Do not select requests using current labels.
        if i % 4 != 0:
            continue

        if anchor is None:
            continue

        assert (
            anchor["step"] < m["current_step"]
        )

        paths = anchor["images"] + images[2:]

        assert all(Path(p).is_file() for p in paths)

        r = copy.deepcopy(row)

        r["id"] = row["id"] + "|anchor20"

        parts = [
            x for x in r["messages"][1]["content"]
            if x["type"] == "image"
        ]

        for part, path in zip(parts, paths):
            part["image"] = path

        # Ground truth for offline scoring only.
        regressed = [
            g
            for g, a, b in zip(
                GOALS,
                anchor["predicates"],
                current
            )
            if a and not b
        ]

        answer = {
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
                "is observed."
            ),
            "decision": (
                "record_pending_recovery"
                if regressed
                else "continue_monitoring"
            )
        }

        r["messages"][-1]["content"] = (
            json.dumps(answer)
        )

        r["metadata"].update({
            "original_id": row["id"],
            "anchor_step": anchor["step"],
            "anchor_predicates": anchor["predicates"],
            "oracle_anchor": True,
            "anchor_age_steps": (
                m["current_step"] - anchor["step"]
            )
        })

        result.append(r)

        requests += 1

        positive_requests += int(
            GOALS[0] in regressed
        )

    stats.append({
        "episode": eid,
        "anchor_updates": anchor_updates,
        "requests": requests,
        "positive_requests": positive_requests
    })

assert result
assert len({r["id"] for r in result}) == len(result)

OUT.write_text(
    "".join(
        json.dumps(r) + "\n"
        for r in result
    )
)

for item in stats:
    print(item)

print("\n========== ANCHOR PANEL ==========")

print("Source episodes:", len(episodes))
print("Inference requests:", len(result))

print("Episodes with requests:",
      sum(s["requests"] > 0 for s in stats))

print("Episodes with visible regression:",
      sum(s["positive_requests"] > 0 for s in stats))

print("Labels:", dict(Counter(
    bool(json.loads(
        r["messages"][-1]["content"]
    )["regressed_goals"])
    for r in result
)))

print("Maximum anchor age:",
      max(r["metadata"]["anchor_age_steps"]
          for r in result))

print("PASS: Causal keyframe memory replay")
