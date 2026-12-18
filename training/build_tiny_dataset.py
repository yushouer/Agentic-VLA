import json
import random
from pathlib import Path
from collections import defaultdict, Counter

rng = random.Random(42)

src = Path("data/agent_sft_pilot/train.jsonl")

rows = [
    json.loads(line)
    for line in src.read_text().splitlines()
    if line.strip()
]

assert all(r["split"] == "train" for r in rows)

selected = []

# 1. Spatial: two complete contrastive pairs.
pairs = defaultdict(list)

for row in rows:
    if row["type"] != "spatial_vqa":
        continue

    group = row["metadata"]["contrastive_group"]

    if group:
        pairs[group].append(row)

valid_pairs = [
    group for group in pairs.values()
    if len(group) == 2
    and {r["metadata"]["label"] for r in group}
        == {True, False}
]

assert len(valid_pairs) >= 2

for pair in rng.sample(valid_pairs, 2):
    selected.extend(pair)

# 2. Temporal: cover all available common transitions.
temporal = defaultdict(list)

for row in rows:
    if row["type"] == "temporal_judge":
        temporal[row["metadata"]["change"]].append(row)

for kind, count in [
    ("unchanged_unsatisfied", 1),
    ("unchanged_satisfied", 1),
    ("became_satisfied", 2),
]:
    selected.extend(rng.sample(temporal[kind], count))

# 3. Memory: different completion stages.
memory = defaultdict(list)

for row in rows:
    if row["type"] == "memory_cot":
        answer = json.loads(row["messages"][-1]["content"])

        n_completed = len(answer["completed_goals"])

        memory[n_completed].append(row)

for n_completed in [0, 1, 2]:
    selected.extend(rng.sample(memory[n_completed], 1))

used = {r["id"] for r in selected}

remaining = [
    r for r in memory[1] if r["id"] not in used
]

selected.extend(rng.sample(remaining, 1))

rng.shuffle(selected)

assert len(selected) == 12
assert len({r["id"] for r in selected}) == 12

out = Path("data/agent_sft_tiny/train.jsonl")

with out.open("w") as f:
    for row in selected:
        f.write(json.dumps(row) + "\n")

print("Samples:", len(selected))
print("Types:", dict(Counter(r["type"] for r in selected)))

for row in selected:
    print(row["id"])
    print(row["messages"][-1]["content"])

print("PASS: Tiny overfit dataset")
