import json
from pathlib import Path

import numpy as np

ROOT = Path("results/day25/eval_a_base")

OUT = Path("results/day26/paired_snapshots")
OUT.mkdir(parents=True, exist_ok=True)

TEMPLATE = Path(
    "results/day17/dev_snapshots/"
    "episode_25/recovery_start.npz"
)

MAX_STEPS = 520

with np.load(TEMPLATE) as z:
    expected_keys = set(z.files)

reports = []

for eid in range(25, 35):

    folder = ROOT / f"episode_{eid}"

    path = folder / "recovery_segment.npz"

    assert path.is_file(), path

    with np.load(path) as z:

        state = z["pre_predicates"][0]

        assert state.tolist() == [False, True]

        start = int(z["steps"][0])
        budget = MAX_STEPS - start

        assert budget > 0

        instruction = (
            "put both the cream cheese box "
            "and the butter in the basket"
        )

        fields = {
            "sim_state": z["initial_sim_state"],
            "image": z["image"][0],
            "wrist_image": z["wrist_image"][0],
            "state": z["state"][0].astype(np.float64),
            "predicates": state,
            "values": state,
            "step": np.asarray(start),
            "start_step": np.asarray(start),
            "harvest_start": np.asarray(start),
            "budget": np.asarray(budget),
            "remaining_budget": np.asarray(budget, dtype=np.int64),
            "episode": np.asarray(eid),
            "episode_id": np.asarray(eid),
            "init_state_id": np.asarray(eid),
            "instruction": np.asarray(instruction)
        }

        unknown = expected_keys - fields.keys()

        assert not unknown, (
            "Unmapped snapshot fields", unknown
        )

        arrays = {
            key: fields[key]
            for key in expected_keys
        }

        dst = OUT / f"episode_{eid}"
        dst.mkdir(exist_ok=True)

        np.savez_compressed(
            dst / "recovery_start.npz",
            **arrays
        )

        report = {
            "init_state_id": eid,
            "start_step": start,
            "budget": budget,
            "predicates": state.tolist()
        }

        reports.append(report)

        print(report)

assert len(reports) == 10

(OUT / "manifest.json").write_text(
    json.dumps(reports, indent=2)
)

print("PASS: Exported 10 paired recovery snapshots")
