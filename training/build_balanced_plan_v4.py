import json
import random
from pathlib import Path
from collections import defaultdict, Counter

rng = random.Random(42)

OUT = Path("results/day22")
OUT.mkdir(exist_ok=True)

DATA = Path("data/agent_sft_v4/train.jsonl")

rows = [
    json.loads(line)
    for line in DATA.read_text().splitlines()
    if line.strip()
]

lookup = {r["id"]: r for r in rows}

old = json.loads(
    Path("results/day19/balanced_plan.json").read_text()
)

def answer(r):
    return json.loads(r["messages"][-1]["content"])

def key(r):

    a = answer(r)

    return (
        a["object"],
        a["relation"],
        a["target"],
        a["satisfied"]
    )

def draw(pool, n):

    assert pool, "Empty sampling pool"

    # Round-robin across episode IDs.
    # Prefer diverse episodes over adjacent frames.
    result = []

    while len(result) < n:

        groups = defaultdict(list)

        for r in pool:
            groups[r["episode_id"]].append(r)

        for group in groups.values():
            rng.shuffle(group)

        while groups and len(result) < n:

            ids = list(groups)
            rng.shuffle(ids)

            for eid in ids:

                if len(result) >= n:
                    break

                result.append(groups[eid].pop())

                if not groups[eid]:
                    del groups[eid]

    return result

spatial = [
    r for r in rows
    if r["type"] == "spatial_vqa"
]

groups = defaultdict(list)

for r in spatial:

    g = r["metadata"].get("contrastive_group")

    if (
        g is not None
        and r["source"] == "controlled_perturbation"
    ):

        groups[(r["episode_id"], g)].append(r)

forward = []
reverse = []

for group in groups.values():

    if len(group) != 2:
        continue

    labels = {
        answer(r)["object"]: answer(r)["satisfied"]
        for r in group
    }

    item = {
        "episode_id": group[0]["episode_id"],
        "rows": group
    }

    if labels == {
        "cream cheese box": True,
        "butter": False
    }:
        forward.append(item)

    elif labels == {
        "cream cheese box": False,
        "butter": True
    }:
        reverse.append(item)

assert len(forward) >= 20
assert len(reverse) >= 20

pairs = draw(forward, 20) + draw(reverse, 20)

rng.shuffle(pairs)

pair_rows = [
    r for p in pairs for r in p["rows"]
]

used = {r["id"] for r in pair_rows}

selected = list(pair_rows)

counts = Counter(key(r) for r in selected)

pools = defaultdict(list)

for r in spatial:

    if r["id"] not in used:
        pools[key(r)].append(r)

relations = sorted({
    key(r)[:3] for r in spatial
})

assert len(relations) == 6

for relation in relations:

    for label in [True, False]:

        k = relation + (label,)

        remaining = 80 - counts[k]

        assert remaining >= 0

        if not remaining:
            continue

        pool = pools[k]

        obj = relation[0]

        if obj in ["cream cheese box", "butter"]:

            demo = [
                r for r in pool
                if r["source"] == "demonstration"
            ]

            rollout = [
                r for r in pool
                if r["source"] == "controlled_perturbation"
            ]

            # Each label has 20 paired rollout samples.
            # Add 30 demonstration + 30 rollout samples.
            assert remaining == 60

            selected.extend(draw(demo, 30))
            selected.extend(draw(rollout, 30))

        else:

            selected.extend(draw(pool, remaining))

counts = Counter(key(r) for r in selected)

assert len(selected) == 960
assert len(counts) == 12
assert all(n == 80 for n in counts.values())

# Keep non-spatial samples in their original
# optimizer step and microbatch positions.

batches = [list(b) for b in old["batches"]]

slots = []

for i, batch in enumerate(batches):

    for j, uid in enumerate(batch):

        if lookup[uid]["type"] == "spatial_vqa":
            slots.append((i, j))

assert len(slots) == 960

by_batch = defaultdict(list)

for i, j in slots:
    by_batch[i].append(j)

eligible = [
    i for i, js in by_batch.items()
    if len(js) >= 2
]

rng.shuffle(eligible)

assert len(eligible) >= len(pairs)

occupied = set()

for i, pair in zip(eligible, pairs):

    js = by_batch[i][:2]

    group = list(pair["rows"])
    rng.shuffle(group)

    for j, row in zip(js, group):

        batches[i][j] = row["id"]
        occupied.add((i, j))

# Remaining samples retain exact label quotas.
singles = selected[len(pair_rows):]

rng.shuffle(singles)

free = [s for s in slots if s not in occupied]

assert len(free) == len(singles)

for (i, j), row in zip(free, singles):

    batches[i][j] = row["id"]

for old_batch, new_batch in zip(old["batches"], batches):

    for a, b in zip(old_batch, new_batch):

        if lookup[a]["type"] != "spatial_vqa":
            assert a == b

final = [
    lookup[uid]
    for batch in batches
    for uid in batch
]

assert len(final) == 2400

spatial_final = [
    r for r in final
    if r["type"] == "spatial_vqa"
]

assert Counter(
    key(r) for r in spatial_final
) == counts

plan = {
    **old,
    "dataset": str(DATA),
    "batches": batches
}

(OUT / "balanced_plan_v4.json").write_text(
    json.dumps(plan, indent=2)
)

print("========== V4 TRAINING PLAN ==========")

print("Total draws:", len(final))
print("Unique samples:", len({r["id"] for r in final}))

print("Types:", dict(Counter(
    r["type"] for r in final
)))

print("Sources:", dict(Counter(
    r["source"] for r in final
)))

print("Forward contrastive pairs:", 20)
print("Reverse contrastive pairs:", 20)

for k, n in sorted(counts.items()):

    group = [
        r for r in spatial_final
        if key(r) == k
    ]

    unique = len({r["id"] for r in group})

    episodes = len({
        r["episode_id"] for r in group
    })

    print({
        "relation": k,
        "draws": n,
        "unique": unique,
        "episodes": episodes,
        "sources": dict(Counter(
            r["source"] for r in group
        ))
    })

print("Dense recovery draws:", sum(
    bool(r["metadata"].get("dense_recovery"))
    for r in spatial_final
))

repeats = Counter(r["id"] for r in final)

print("Maximum sample repeat:", max(repeats.values()))

print("PASS: Exact conditional label balance")
print("PASS: Non-spatial training samples unchanged")
