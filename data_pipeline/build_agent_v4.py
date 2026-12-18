import copy
import json
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image

V3 = Path("data/agent_sft_v3")
V4 = Path("data/agent_sft_v4")

V4.mkdir(parents=True, exist_ok=True)

image_root = V4 / "recovery_images"
image_root.mkdir(exist_ok=True)

def read(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

def target(row):
    return json.loads(row["messages"][-1]["content"])

train = read(V3 / "train.jsonl")

assert len(train) == 4267

manifest = json.loads(
    Path("results/day15/recovery_audit/manifest.json")
    .read_text()
)

objects = ["cream cheese box", "butter"]

templates = {
    obj: next(
        r for r in train
        if r["type"] == "spatial_vqa"
        and r["source"] == "controlled_perturbation"
        and target(r)["object"] == obj
    )
    for obj in objects
}

extra = []
used_episodes = set()

for item in manifest:

    eid = item["init_state_id"]

    assert 5 <= eid <= 24

    path = Path(item["path"])

    if not path.is_file():
        continue

    with np.load(path) as z:

        pre = z["pre_predicates"]

        candidates = np.flatnonzero(
            (~pre[:, 0]) & pre[:, 1]
        )

        if not len(candidates):
            continue

        steps = z["steps"]

        # Temporal subsampling.
        positions = np.linspace(
            0, len(candidates) - 1,
            min(5, len(candidates)),
            dtype=int
        )

        selected = []

        for idx in candidates[positions]:

            if (
                not selected
                or steps[idx] - steps[selected[-1]] >= 20
            ):
                selected.append(int(idx))

        episode_id = (
            f"rollout|libero_10|task_01|init_{eid:02d}"
        )

        used_episodes.add(eid)

        for idx in selected:

            step = int(steps[idx])

            paths = []

            for view, key in [
                ("main", "image"),
                ("wrist", "wrist_image")
            ]:

                arr = z[key][idx]

                assert arr.shape == (224, 224, 3)
                assert arr.dtype == np.uint8

                dst = image_root / (
                    f"init_{eid:02d}_step_{step:04d}_{view}.png"
                )

                Image.fromarray(arr).save(dst)

                paths.append(str(dst))

            group = f"dense_reverse_{eid}_{step}"

            for i, obj in enumerate(objects):

                row = copy.deepcopy(templates[obj])

                row["id"] = (
                    f"{episode_id}|dense_{step}|spatial_{i}"
                )

                row["episode_id"] = episode_id
                row["split"] = "train"

                image_parts = [
                    p for p in row["messages"][1]["content"]
                    if p["type"] == "image"
                ]

                assert len(image_parts) == 2

                for part, img in zip(image_parts, paths):
                    part["image"] = img

                answer = target(row)

                answer["satisfied"] = bool(pre[idx, i])

                row["messages"][-1]["content"] = json.dumps(
                    answer
                )

                row["metadata"] = {
                    "step": step,
                    "goal_index": i,
                    "label": bool(pre[idx, i]),
                    "contrastive": True,
                    "contrastive_group": group,
                    "dense_recovery": True,
                    "init_state_id": eid
                }

                extra.append(row)

rows = train + extra

assert len({r["id"] for r in rows}) == len(rows)

with (V4 / "train.jsonl").open("w") as f:

    for row in rows:
        f.write(json.dumps(row) + "\n")

# Preserve the original evaluation sets.
for split in ["dev", "test"]:

    (V4 / f"{split}.jsonl").write_bytes(
        (V3 / f"{split}.jsonl").read_bytes()
    )

train_ids = {r["episode_id"] for r in rows}

for split in ["dev", "test"]:

    ids = {
        r["episode_id"]
        for r in read(V4 / f"{split}.jsonl")
    }

    assert not train_ids & ids

print("========== V4 DATASET ==========")

print("Original train:", len(train))
print("New dense spatial:", len(extra))
print("New observations:", len(extra) // 2)
print("New source episodes:", len(used_episodes))
print("Total train:", len(rows))

print("New labels:", dict(Counter(
    (
        target(r)["object"],
        target(r)["satisfied"]
    )
    for r in extra
)))

assert all(
    (target(r)["object"], target(r)["satisfied"])
    in [
        ("cream cheese box", False),
        ("butter", True)
    ]
    for r in extra
)

print("PASS: Dense reverse contrastive supervision")
print("PASS: Dev/test unchanged")
