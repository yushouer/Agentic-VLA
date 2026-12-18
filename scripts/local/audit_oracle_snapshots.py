import json
from pathlib import Path

import numpy as np

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from eval_skills import build_wire_obs

suite = benchmark.get_benchmark_dict()["libero_10"]()
task = suite.get_task(1)

bddl = (
    Path(get_libero_path("bddl_files"))
    / task.problem_folder
    / task.bddl_file
)

env = OffScreenRenderEnv(
    bddl_file_name=str(bddl),
    camera_heights=448,
    camera_widths=448,
    ignore_done=True
)

domain = env.env
goals = domain.parsed_problem["goal_state"]

paths = sorted(
    Path("results/day26/paired_snapshots")
    .glob("episode_*/recovery_start.npz")
)

assert len(paths) == 10

reports = []

def mae(a, b):
    return float(
        np.abs(
            a.astype(np.float64)
            - b.astype(np.float64)
        ).mean()
    )

def restore(z, eid):

    env.seed(42 + eid)
    env.reset()

    obs = env.set_init_state(z["sim_state"])

    wire = build_wire_obs(
        obs, str(z["instruction"].item()), 224
    )

    return {
        "sim_state": env.sim.get_state().flatten().copy(),
        "state": np.asarray(
            wire["observation/state"]
        ).copy(),
        "image": np.asarray(
            wire["observation/image"]
        ).copy(),
        "wrist": np.asarray(
            wire["observation/wrist_image"]
        ).copy(),
        "predicates": [
            bool(domain._eval_predicate(g))
            for g in goals
        ]
    }

try:

    for path in paths:

        with np.load(path) as z:

            eid = int(z["init_state_id"])

            a = restore(z, eid)
            b = restore(z, eid)

            diff = np.abs(a["state"] - z["state"])

            report = {
                "init_state_id": eid,

                "predicates": a["predicates"],

                "sim_state_error": float(
                    np.max(np.abs(
                        a["sim_state"] - z["sim_state"]
                    ))
                ),

                "state_error": float(diff.max()),

                "state_error_by_dim": diff.tolist(),

                "main_mae": mae(
                    a["image"], z["image"]
                ),

                "wrist_mae": mae(
                    a["wrist"], z["wrist_image"]
                ),

                "repeat_sim_error": float(
                    np.max(np.abs(
                        a["sim_state"] - b["sim_state"]
                    ))
                ),

                "repeat_state_error": float(
                    np.max(np.abs(
                        a["state"] - b["state"]
                    ))
                ),

                "repeat_main_mae": mae(
                    a["image"], b["image"]
                ),

                "repeat_wrist_mae": mae(
                    a["wrist"], b["wrist"]
                ),

                "repeat_predicates_equal": (
                    a["predicates"] == b["predicates"]
                )
            }

            reports.append(report)

            print(json.dumps(report), flush=True)

finally:
    env.close()

out = Path("results/day26/snapshot_audit.json")

out.write_text(json.dumps(reports, indent=2))

print("\n========== SNAPSHOT AUDIT ==========")

print("Snapshots:", len(reports))

for key in [
    "sim_state_error",
    "state_error",
    "main_mae",
    "wrist_mae",
    "repeat_sim_error",
    "repeat_state_error",
    "repeat_main_mae",
    "repeat_wrist_mae"
]:

    print("Max", key, ":",
          max(r[key] for r in reports))

print("Valid predicates:", sum(
    r["predicates"] == [False, True]
    and r["repeat_predicates_equal"]
    for r in reports
))
