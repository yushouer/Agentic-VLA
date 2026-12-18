import json
import random
from pathlib import Path
from collections import Counter, defaultdict

rng = random.Random(42)

rows = [
    json.loads(line)
    for line in Path(
        "data/agent_sft_v3/dev.jsonl"
    ).read_text().splitlines()
    if line.strip()
]

assert len(rows) == 1170
assert all(r["split"] == "dev" for r in rows)

demo = [
    r for r in rows
    if r["source"] == "demonstration"
]

failure = [
    r for r in rows
    if r["source"] == "controlled_perturbation"
]

assert len(demo) == 994
assert len(failure) == 176


def answer(r):
    return json.loads(r["messages"][-1]["content"])


def stratified(pool, key_fn, n):

    groups = defaultdict(list)

    for r in pool:
        groups[key_fn(r)].append(r)

    for group in groups.values():
        rng.shuffle(group)

    selected = []

    while len(selected) < n:

        active = [
            k for k, v in groups.items() if v
        ]

        if not active:
            break

        rng.shuffle(active)

        for k in active:

            if len(selected) >= n:
                break

            selected.append(groups[k].pop())

    return selected


# 1. Preserve complete contrastive pairs.
spatial = [
    r for r in demo
    if r["type"] == "spatial_vqa"
]

groups = defaultdict(list)

for r in spatial:

    g = r["metadata"].get("contrastive_group")

    if g is not None:
        groups[(r["episode_id"], g)].append(r)

pairs = [
    group for group in groups.values()
    if len(group) == 2
    and answer(group[0])["satisfied"]
        != answer(group[1])["satisfied"]
]

pair_ids = {
    r["id"]
    for group in pairs
    for r in group
}

selected_pairs = stratified(
    pairs,
    lambda group: tuple(sorted(
        (answer(r)["object"], answer(r)["satisfied"])
        for r in group
    )),
    24
)

spatial_selected = [
    r for group in selected_pairs
    for r in group
]

# 2. Balance remaining relation-label groups.
spatial_selected += stratified(
    [
        r for r in spatial
        if r["id"] not in pair_ids
    ],
    lambda r: (
        answer(r)["object"],
        answer(r)["relation"],
        answer(r)["target"],
        answer(r)["satisfied"]
    ),
    120 - len(spatial_selected)
)

# 3. Temporal change categories.
temporal = stratified(
    [
        r for r in demo
        if r["type"] == "temporal_judge"
    ],
    lambda r: answer(r)["change"],
    80
)

# 4. Memory progress and regression.
memory = stratified(
    [
        r for r in demo
        if r["type"] == "memory_cot"
    ],
    lambda r: (
        len(answer(r)["completed_goals"]),
        bool(answer(r)["regressed"])
    ),
    48
)

# 5. Include ALL controlled-perturbation dev data.
panel = (
    spatial_selected
    + temporal
    + memory
    + failure
)

assert len({r["id"] for r in panel}) == len(panel)

rng.shuffle(panel)

out = Path("results/day20/eval_panel.jsonl")

with out.open("w") as f:
    for row in panel:
        f.write(json.dumps(row) + "\n")

print("========== EVALUATION PANEL ==========")
print("Samples:", len(panel))
print("Sources:", dict(Counter(
    r["source"] for r in panel
)))
print("Types:", dict(Counter(
    r["type"] for r in panel
)))
print("Temporal:", dict(Counter(
    answer(r)["change"]
    for r in panel
    if r["type"] == "temporal_judge"
)))
print("Failure:", dict(Counter(
    bool(answer(r)["regressed_goals"])
    for r in panel
    if r["type"] == "failure_diagnosis"
)))
print("PASS: Fixed evaluation panel")
