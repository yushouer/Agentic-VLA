import json
import random
from pathlib import Path
from collections import Counter, defaultdict

rng = random.Random(42)

ROOT = Path("data/agent_sft_v3")
OUT = Path("results/day19")
OUT.mkdir(parents=True, exist_ok=True)

rows = [
    json.loads(line)
    for line in (ROOT / "train.jsonl").read_text().splitlines()
    if line.strip()
]

assert len(rows) == 4267
assert all(r["split"] == "train" for r in rows)
assert len({r["id"] for r in rows}) == len(rows)

by_type = defaultdict(list)

for r in rows:
    by_type[r["type"]].append(r)


def target(r):
    return json.loads(r["messages"][-1]["content"])


def draw(pool, n):
    # Sample without replacement inside each cycle.
    assert pool, "Empty sampling pool"

    result = []

    while len(result) < n:
        cycle = list(pool)
        rng.shuffle(cycle)
        result.extend(cycle)

    return result[:n]


def allocate(n, keys):
    assert keys
    q, rem = divmod(n, len(keys))
    return {
        k: q + int(i < rem)
        for i, k in enumerate(keys)
    }


def source_mix(pool, n, rollout_ratio=0.2):

    if n == 0:
        return []

    demo = [
        r for r in pool
        if r["source"] == "demonstration"
    ]

    rollout = [
        r for r in pool
        if r["source"] == "controlled_perturbation"
    ]

    if not demo or not rollout:
        return draw(pool, n)

    k = round(n * rollout_ratio)

    result = draw(rollout, k) + draw(demo, n-k)
    rng.shuffle(result)

    return result


# =========================================
# 1. Spatial VQA: preserve contrastive pairs
# =========================================

spatial = by_type["spatial_vqa"]

groups = defaultdict(list)

for r in spatial:

    g = r["metadata"].get("contrastive_group")

    if g is not None:
        groups[(r["episode_id"], g)].append(r)

pairs = []
pair_ids = set()

for key, group in groups.items():

    if len(group) != 2:
        raise ValueError(f"Invalid contrastive group: {key}")

    a, b = [target(r) for r in group]

    assert a["satisfied"] != b["satisfied"]
    assert a["object"] != b["object"]

    pairs.append(group)

    pair_ids.update(r["id"] for r in group)

selected_pairs = draw(pairs, 240)

# Non-contrastive samples: balance each
# object-relation-target combination.

single_pool = defaultdict(lambda: defaultdict(list))

for r in spatial:

    if r["id"] in pair_ids:
        continue

    a = target(r)

    key = (
        a["object"],
        a["relation"],
        a["target"]
    )

    assert type(a["satisfied"]) is bool

    single_pool[key][a["satisfied"]].append(r)

keys = sorted(
    k for k, v in single_pool.items()
    if v[True] and v[False]
)

excluded = sorted(set(single_pool) - set(keys))

print("Spatial balanced relation groups:", len(keys))
print("One-sided singleton groups:", excluded)

spatial_single = []

for key, n in allocate(240, keys).items():

    for label in [True, False]:

        spatial_single.extend(
            source_mix(
                single_pool[key][label],
                n
            )
        )

assert len(spatial_single) == 480


# =========================================
# 2. Temporal transition-balanced sampling
# =========================================

temporal = defaultdict(list)

for r in by_type["temporal_judge"]:

    temporal[target(r)["change"]].append(r)

temporal_quota = {
    "unchanged_satisfied": 216,
    "unchanged_unsatisfied": 216,
    "became_satisfied": 180,
    "became_unsatisfied": 108
}

selected_temporal = []

for change, n in temporal_quota.items():

    selected_temporal.extend(
        source_mix(
            temporal[change],
            n,
            rollout_ratio=(
                0.5 if change == "became_unsatisfied"
                else 0.2
            )
        )
    )


# =========================================
# 3. Memory: progress and regression
# =========================================

memory = defaultdict(list)
regression_memory = []

for r in by_type["memory_cot"]:

    a = target(r)

    if a["regressed"]:
        regression_memory.append(r)
    else:
        memory[len(a["completed_goals"])].append(r)

selected_memory = source_mix(
    regression_memory,
    60,
    rollout_ratio=0.5
)

for progress in [0, 1, 2]:

    selected_memory.extend(
        source_mix(memory[progress], 160)
    )


# =========================================
# 4. Failure diagnosis: positive / negative
# =========================================

failure = defaultdict(list)

for r in by_type["failure_diagnosis"]:

    label = bool(target(r)["regressed_goals"])
    failure[label].append(r)

selected_failure = (
    draw(failure[True], 90)
    + draw(failure[False], 90)
)


# =========================================
# 5. Assemble 300 optimizer batches.
# Each batch contains 8 microbatches.
# Contrastive pairs remain in the same update.
# =========================================

singles = (
    spatial_single
    + selected_temporal
    + selected_memory
    + selected_failure
)

assert len(singles) == 1920
assert len(selected_pairs) == 240

rng.shuffle(singles)
rng.shuffle(selected_pairs)

pair_flags = [True] * 240 + [False] * 60
rng.shuffle(pair_flags)

batches = []

for use_pair in pair_flags:

    batch = []

    if use_pair:
        batch.extend(selected_pairs.pop())

    while len(batch) < 8:
        batch.append(singles.pop())

    rng.shuffle(batch)

    batches.append([r["id"] for r in batch])

assert not singles
assert not selected_pairs

lookup = {r["id"]: r for r in rows}

selected = [
    lookup[uid]
    for batch in batches
    for uid in batch
]

assert len(batches) == 300
assert len(selected) == 2400

plan = {
    "seed": 42,
    "dataset": str(ROOT / "train.jsonl"),
    "optimizer_steps": len(batches),
    "gradient_accumulation": 8,
    "batches": batches
}

(OUT / "balanced_plan.json").write_text(
    json.dumps(plan, indent=2)
)

print("\n========== BALANCED TRAINING PLAN ==========")

print("Total draws:", len(selected))
print("Unique samples:", len({r["id"] for r in selected}))
print("Optimizer steps:", len(batches))

print("Types:", dict(Counter(
    r["type"] for r in selected
)))

print("Sources:", dict(Counter(
    r["source"] for r in selected
)))

print("Temporal:", dict(Counter(
    target(r)["change"]
    for r in selected
    if r["type"] == "temporal_judge"
)))

print("Memory regression:", dict(Counter(
    bool(target(r)["regressed"])
    for r in selected
    if r["type"] == "memory_cot"
)))

print("Failure diagnosis:", dict(Counter(
    bool(target(r)["regressed_goals"])
    for r in selected
    if r["type"] == "failure_diagnosis"
)))

print("\nSpatial relation-level distribution:")

distribution = defaultdict(Counter)

for r in selected:

    if r["type"] != "spatial_vqa":
        continue

    a = target(r)

    key = (
        a["object"],
        a["relation"],
        a["target"]
    )

    distribution[key][a["satisfied"]] += 1

for key, counts in sorted(distribution.items()):
    print(key, dict(counts))

repeats = Counter(r["id"] for r in selected)

print("Maximum sample repeat:", max(repeats.values()))

print("PASS: Balanced training plan generated")
