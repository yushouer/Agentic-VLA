import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path("data/demo_states_v2")
AUDIT = Path("results/day11/data_quality/audit_report.json")
OUT = Path("data/agent_sft_v2")
OUT.mkdir(parents=True, exist_ok=True)

# Explicit semantic mapping for verified tasks.
# Unknown entities must not silently receive guessed labels.
NAMES = {

    "alphabet_soup_1": "alphabet soup can",
    "flat_stove_1_cook_region": "stove cooking surface",
    "wooden_cabinet_1_top_region": "top drawer of the cabinet",

    "cream_cheese_1": "cream cheese box",
    "butter_1": "butter",
    "basket_1_contain_region": "basket",
    "akita_black_bowl_1": "black bowl",
    "plate_1": "plate",
}


def goal_info(goal):
    relation, obj, target = goal

    assert relation in ["in", "on"], goal

    return {
        "object": NAMES[obj],
        "target": NAMES[target],
        "relation": relation,
    }


def goal_text(goal):
    g = goal_info(goal)
    return f"{g['object']} {g['relation']} {g['target']}"


def image_parts(paths):
    parts = []

    for path in paths:
        assert Path(path).is_file(), path
        parts.append({
            "type": "image",
            "image": path
        })

    return parts


def text_part(text):
    return {"type": "text", "text": text}


def observation_parts(paths, title):
    assert len(paths) == 2

    return [
        text_part(title + " — main camera"),
        *image_parts(paths[:1]),
        text_part(title + " — wrist camera"),
        *image_parts(paths[1:]),
    ]


# 1. Read accepted demonstrations.
reports = json.loads(AUDIT.read_text())

accepted = {
    (r["suite"], r["task"], r["demo"])
    for r in reports
    if r["passed"]
}

episodes = defaultdict(list)

for path in sorted(ROOT.glob("*/*/samples.jsonl")):

    suite = path.parent.parent.name
    task = path.parent.name

    for line in path.read_text().splitlines():

        if not line.strip():
            continue

        row = json.loads(line)

        key = (suite, task, row["demo"])

        if key in accepted:
            episodes[key].append(row)

assert episodes, "No accepted demonstrations"


# 2. Split episodes before generating samples.
task_groups = defaultdict(list)

for key in episodes:
    task_groups[key[:2]].append(key)


# Preserve all existing Pilot assignments.
frozen_path = Path(
    "data/agent_sft_v1/split_manifest.json"
)

frozen = json.loads(frozen_path.read_text())

split_map = {
    key: frozen["|".join(key)]
    for key in episodes
    if "|".join(key) in frozen
}

# Allocate only new episodes.
for task, keys in sorted(task_groups.items()):

    keys = sorted(
        keys,
        key=lambda k: hashlib.sha256(
            ("42|" + "|".join(k)).encode()
        ).hexdigest()
    )

    n = len(keys)

    n_dev = max(1, round(n * 0.15))
    n_test = max(1, round(n * 0.15))

    targets = {
        "train": n - n_dev - n_test,
        "dev": n_dev,
        "test": n_test
    }

    counts = Counter(
        split_map[key]
        for key in keys
        if key in split_map
    )

    for key in keys:

        if key in split_map:
            continue

        split = max(
            targets,
            key=lambda s: targets[s] - counts[s]
        )

        split_map[key] = split
        counts[split] += 1

# Verify previous split assignments remain unchanged.
for key, split in split_map.items():

    uid = "|".join(key)

    if uid in frozen:
        assert split == frozen[uid]

print("PASS: Pilot split assignments preserved")


# 3. Common multimodal SFT format.
samples = []


def emit(key, kind, uid, content, answer, metadata):

    sample = {
        "id": "|".join(key) + "|" + uid,
        "type": kind,
        "split": split_map[key],
        "suite": key[0],
        "task": key[1],
        "episode_id": "|".join(key),
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a robot manipulation state verifier. "
                    "Distinguish target objects and spatial relations. "
                    "Return only the requested JSON."
                )
            },
            {
                "role": "user",
                "content": content
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    answer,
                    ensure_ascii=False
                )
            }
        ],
        "metadata": metadata
    }

    samples.append(sample)


# 4. Generate Spatial VQA, Temporal Judge and Memory-CoT.
for key, rows in sorted(episodes.items()):

    rows = sorted(rows, key=lambda r: r["step"])

    assert len({r["step"] for r in rows}) == len(rows)

    goals = rows[0]["goals"]
    labels = [goal_text(g) for g in goals]

    assert all(r["goals"] == goals for r in rows)

    # Spatial VQA / Object Contrastive VQA.
    for row in rows:

        step = row["step"]
        values = row["predicates"]

        assert len(values) == len(goals)

        contrastive = (
            len(values) > 1
            and any(values)
            and not all(values)
        )

        for i, goal in enumerate(goals):

            info = goal_info(goal)

            question = (
                f"Is the {info['object']} "
                f"{info['relation']} "
                f"the {info['target']}? "
                "Return object, target, relation, satisfied."
            )

            content = observation_parts(
                row["images"], "Current observation"
            )

            content.append(text_part(question))

            answer = {
                **info,
                "satisfied": bool(values[i])
            }

            emit(
                key,
                "spatial_vqa",
                f"spatial_{step}_{i}",
                content,
                answer,
                {
                    "step": step,
                    "goal_index": i,
                    "label": bool(values[i]),
                    "contrastive": contrastive,
                    "contrastive_group": (
                        "|".join(key) + f"|{step}"
                        if contrastive else None
                    )
                }
            )

    # Temporal Judge and Memory-CoT.
    for prev, curr in zip(rows[:-1], rows[1:]):

        old = prev["predicates"]
        new = curr["predicates"]

        assert prev["step"] < curr["step"]

        content_base = (
            observation_parts(
                prev["images"], "Earlier observation"
            )
            + observation_parts(
                curr["images"], "Current observation"
            )
        )

        # Per-goal temporal supervision.
        for i, goal in enumerate(goals):

            before = bool(old[i])
            after = bool(new[i])

            if not before and after:
                change = "became_satisfied"
            elif before and not after:
                change = "became_unsatisfied"
            elif after:
                change = "unchanged_satisfied"
            else:
                change = "unchanged_unsatisfied"

            answer = {
                "previous_satisfied": before,
                "current_satisfied": after,
                "change": change
            }

            question = (
                f"Compare the earlier and current observations. "
                f"Target relation: {labels[i]}. "
                "Return previous_satisfied, "
                "current_satisfied, and change."
            )

            emit(
                key,
                "temporal_judge",
                f"temporal_{prev['step']}_{curr['step']}_{i}",
                content_base + [text_part(question)],
                answer,
                {
                    "previous_step": prev["step"],
                    "current_step": curr["step"],
                    "goal_index": i,
                    "change": change
                }
            )

        # Multi-goal state reasoning.
        if len(goals) > 1:

            completed = [
                labels[i] for i, v in enumerate(new) if v
            ]

            remaining = [
                labels[i] for i, v in enumerate(new) if not v
            ]

            gained = [
                labels[i] for i in range(len(new))
                if new[i] and not old[i]
            ]

            lost = [
                labels[i] for i in range(len(new))
                if old[i] and not new[i]
            ]

            reason = (
                "Satisfied goals: "
                + ("; ".join(completed) or "none")
                + ". Unsatisfied goals: "
                + ("; ".join(remaining) or "none")
                + "."
            )

            answer = {
                "newly_satisfied": gained,
                "regressed": lost,
                "completed_goals": completed,
                "remaining_goals": remaining,
                "reasoning": reason,
                "decision": (
                    "verify_task_completion"
                    if not remaining
                    else "continue_monitoring"
                )
            }

            question = (
                "Task: " + curr["task"]
                + "\nTarget relations: "
                + "; ".join(labels)
                + "\nCompare the earlier and current state. "
                "Return newly_satisfied, regressed, "
                "completed_goals, remaining_goals, "
                "reasoning, and decision."
            )

            emit(
                key,
                "memory_cot",
                f"memory_{prev['step']}_{curr['step']}",
                content_base + [text_part(question)],
                answer,
                {
                    "previous_step": prev["step"],
                    "current_step": curr["step"],
                    "regression": bool(lost)
                }
            )


# 5. Validate IDs and prevent episode leakage.
ids = [r["id"] for r in samples]
assert len(ids) == len(set(ids))

split_episodes = defaultdict(set)

for row in samples:
    split_episodes[row["split"]].add(row["episode_id"])

for a, b in [
    ("train", "dev"),
    ("train", "test"),
    ("dev", "test"),
]:
    assert not (
        split_episodes[a] & split_episodes[b]
    ), (a, b)

assert samples

# 6. Save datasets and split manifest.
for split in ["train", "dev", "test"]:

    selected = [
        r for r in samples if r["split"] == split
    ]

    with (OUT / f"{split}.jsonl").open("w") as f:
        for row in selected:
            f.write(json.dumps(
                row, ensure_ascii=False
            ) + "\n")

with (OUT / "split_manifest.json").open("w") as f:
    json.dump(
        {"|".join(k): v for k, v in split_map.items()},
        f, indent=2
    )

# 7. Statistics.
print("========== MULTITASK DATASET ==========")
print("Total episodes:", len(episodes))
print("Total SFT samples:", len(samples))

print("\nTypes:", dict(Counter(
    r["type"] for r in samples
)))

print("\n========== SPLITS ==========")

for split in ["train", "dev", "test"]:

    selected = [
        r for r in samples if r["split"] == split
    ]

    print(
        split,
        "episodes:", len(split_episodes[split]),
        "samples:", len(selected),
        "types:", dict(Counter(
            r["type"] for r in selected
        ))
    )

print("\n========== SPATIAL LABELS ==========")

spatial = [
    r for r in samples if r["type"] == "spatial_vqa"
]

print("Labels:", dict(Counter(
    r["metadata"]["label"] for r in spatial
)))

print("Contrastive samples:", sum(
    r["metadata"]["contrastive"] for r in spatial
))

print("\n========== TEMPORAL LABELS ==========")

print(dict(Counter(
    r["metadata"]["change"]
    for r in samples
    if r["type"] == "temporal_judge"
)))

print("\nPASS: No episode leakage")
print("PASS: Multi-task SFT dataset generated")
