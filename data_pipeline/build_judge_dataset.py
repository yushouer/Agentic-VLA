import json
from pathlib import Path

import imageio.v2 as imageio
from PIL import Image

ROOT = Path("results/day03/skill_benchmark")
OUT = Path("data/judge_vqa_v0")
OUT.mkdir(parents=True, exist_ok=True)

OBJECTS = [
    "cream cheese box",
    "butter"
]

samples = []

for path in sorted(ROOT.glob("A_ep*.json")):

    data = json.loads(path.read_text())
    summary = data["summary"]
    trajectory = data["trajectory"]

    video = path.with_suffix(".mp4")
    reader = imageio.get_reader(str(video))

    episode = summary["episode"]
    init_id = summary["init_state_id"]

    # Split by initial-state group.
    split = "dev" if init_id < 3 else "holdout"

    states = {
        row["step"]: row["predicates"]
        for row in trajectory
    }
    states[0] = [False, False]

    try:
        frame_count = reader.count_frames()

        assert frame_count == len(trajectory) + 1, (
            path, frame_count, len(trajectory)
        )

        for obj_idx, obj_name in enumerate(OBJECTS):

            positives = [
                t for t, values in states.items()
                if values[obj_idx]
            ]

            if not positives:
                continue

            first_hit = min(positives)

            hard_negatives = [
                t for t, values in states.items()
                if 0 < t <= first_hit - 8
                and not values[obj_idx]
            ]

            stable_positives = [
                t for t in sorted(states)
                if t >= 4 and all(
                    states.get(k, [False, False])[obj_idx]
                    for k in range(t - 4, t + 1)
                )
            ]

            if not hard_negatives or not stable_positives:
                continue

            selections = [
                ("easy_negative", 0),
                ("hard_negative", max(hard_negatives)),
                ("positive", min(stable_positives))
            ]

            for kind, step in selections:

                frame = reader.get_data(step)

                assert frame.shape[:2] == (224, 448), (
                    path, frame.shape
                )

                uid = f"ep{episode:02d}_obj{obj_idx}_{kind}"

                folder = OUT / split / uid
                folder.mkdir(parents=True, exist_ok=True)

                main_path = folder / "main.png"
                wrist_path = folder / "wrist.png"

                Image.fromarray(
                    frame[:, :224]
                ).save(main_path)

                Image.fromarray(
                    frame[:, 224:]
                ).save(wrist_path)

                label = bool(states[step][obj_idx])

                samples.append({
                    "id": uid,
                    "task_id": 1,
                    "episode": episode,
                    "init_state_id": init_id,
                    "step": step,
                    "split": split,
                    "sample_type": kind,
                    "target_object": obj_name,
                    "images": [
                        str(main_path),
                        str(wrist_path)
                    ],
                    "question": (
                        f"Is the {obj_name} inside the basket?"
                    ),
                    "label": label,
                    "predicate": states[step],
                    "source": str(path)
                })

    finally:
        reader.close()

with (OUT / "dataset.jsonl").open("w") as f:
    for sample in samples:
        f.write(json.dumps(sample) + "\n")

print("========== DATASET SUMMARY ==========")
print("Total samples:", len(samples))

for split in ["dev", "holdout"]:
    rows = [x for x in samples if x["split"] == split]

    print(
        split,
        "samples:", len(rows),
        "positive:", sum(x["label"] for x in rows),
        "negative:", sum(not x["label"] for x in rows)
    )

print("PASS: Judge dataset generated")
