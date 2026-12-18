import json
from pathlib import Path
from collections import Counter

import numpy as np

roots = [
    Path("results/day15/collection_smoke"),
    Path("results/day15/collection_train")
]

stats = Counter()
manifest = []

for root in roots:

    for path in sorted(
        root.glob("episode_*/trajectory.json")
    ):

        data = json.loads(path.read_text())
        s = data["summary"]

        stats["episodes"] += 1
        stats["valid_perturbations"] += int(
            s["injection_valid"]
        )

        npz_path = path.parent / "recovery_segment.npz"

        if not npz_path.exists():
            stats["no_recovery_segment"] += 1
            continue

        with np.load(npz_path) as z:

            n = len(z["actions"])

            aligned = all(
                len(z[key]) == n
                for key in [
                    "image",
                    "wrist_image",
                    "state",
                    "steps",
                    "pre_predicates",
                    "post_predicates"
                ]
            )

            finite = (
                np.isfinite(z["actions"]).all()
                and np.isfinite(z["state"]).all()
            )

            contiguous = bool(
                np.all(np.diff(z["steps"]) == 1)
            )

            stats["recorded_frames"] += n

            valid = bool(
                aligned
                and finite
                and contiguous
                and n > 0
            )

            success = bool(
                valid and s["teacher_candidate"]
            )

            clean = bool(
                success and s["butter_preserved"]
            )

            item = {
                "init_state_id": s["init_state_id"],
                "path": str(npz_path),
                "instruction": s["instruction"],
                "frames": n,
                "state_dim": z["state"].shape[-1],
                "aligned": aligned,
                "finite": bool(finite),
                "contiguous": contiguous,
                "teacher_candidate": success,
                "clean_teacher_candidate": clean,
                "butter_preserved": s["butter_preserved"]
            }

            manifest.append(item)

            stats["valid_segments"] += int(valid)
            stats["teacher_candidates"] += int(success)
            stats["clean_teacher_candidates"] += int(clean)

            if success:
                stats["successful_recovery_frames"] += n

            if clean:
                stats["clean_recovery_frames"] += n

            print(json.dumps(item))

out = Path("results/day15/recovery_audit")
out.mkdir(parents=True, exist_ok=True)

(out / "manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

print("\n========== RECOVERY DATA AUDIT ==========")

for key, value in stats.items():
    print(f"{key}: {value}")
