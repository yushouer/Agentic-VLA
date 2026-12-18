import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

manifest = json.loads(
    Path("results/day15/recovery_audit/manifest.json")
    .read_text()
)

teachers = [
    r for r in manifest
    if r["clean_teacher_candidate"]
]

out = Path("results/day16/recovery_visual_audit")
out.mkdir(parents=True, exist_ok=True)

total_frames = 0
ids = set()

for item in teachers:

    path = Path(item["path"])
    eid = item["init_state_id"]

    assert eid not in ids
    ids.add(eid)

    data = json.loads(
        (path.parent / "trajectory.json").read_text()
    )

    trace = {
        r["step"]: r
        for r in data["trajectory"]
    }

    with np.load(path) as z:

        steps = z["steps"]
        actions = z["actions"]
        states = z["state"]

        n = len(steps)

        assert n >= 10
        assert states.shape == (n, 8)
        assert actions.shape == (n, 7)

        assert z["image"].shape == (n, 224, 224, 3)
        assert z["wrist_image"].shape == (n, 224, 224, 3)

        assert z["image"].dtype == np.uint8
        assert z["wrist_image"].dtype == np.uint8

        assert np.isfinite(states).all()
        assert np.isfinite(actions).all()
        assert np.all(np.diff(steps) == 1)

        pre = z["pre_predicates"]
        post = z["post_predicates"]

        assert np.array_equal(pre[1:], post[:-1])
        assert pre[0].tolist() == [False, True]
        assert post[-5:].all()

        assert pre[:, 1].all()
        assert post[:, 1].all()

        # Verify that each recorded action matches
        # the action actually executed in simulation.
        for i, step in enumerate(steps):

            row = trace[int(step) + 1]

            assert np.allclose(
                actions[i],
                row["action"],
                atol=1e-6
            )

            assert post[i].tolist() == row["predicates"]

        first_hit = int(
            np.flatnonzero(post[:, 0])[0]
        )

        motion = np.linalg.norm(
            actions[:, :6], axis=1
        )

        print({
            "init_state": eid,
            "frames": n,
            "state_shape": states.shape,
            "action_shape": actions.shape,
            "first_effect_index": first_hit,
            "near_zero_motion_ratio": float(
                (motion < 0.02).mean()
            ),
            "action_min": actions.min(axis=0).tolist(),
            "action_max": actions.max(axis=0).tolist()
        })

        # Generate contact sheet: 8 sampled observations.
        indices = np.linspace(
            0, n - 1, 8, dtype=int
        )

        sheet = Image.new(
            "RGB",
            (4 * 224, 2 * 480),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        for j, idx in enumerate(indices):

            x = (j % 4) * 224
            y = (j // 4) * 480

            sheet.paste(
                Image.fromarray(z["image"][idx]),
                (x, y + 24)
            )

            sheet.paste(
                Image.fromarray(z["wrist_image"][idx]),
                (x, y + 248)
            )

            draw.text(
                (x + 4, y + 4),
                f"t={steps[idx]} P={pre[idx].tolist()}",
                fill="black"
            )

        sheet.save(
            out / f"init_{eid:02d}.png"
        )

        total_frames += n

print("\n========== TEACHER VERIFICATION ==========")
print("Teacher episodes:", len(teachers))
print("Initial state IDs:", sorted(ids))
print("Frames:", total_frames)
print("PASS: Dense observation-action alignment")
