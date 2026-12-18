import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from examples.libero.libero_eval_client import build_wire_obs


parser = argparse.ArgumentParser()
parser.add_argument("--suite", type=str, default="libero_10")
parser.add_argument("--task-id", type=int, default=1)
parser.add_argument("--max-demos", type=int, default=1)
parser.add_argument("--resolution", type=int, default=448)
args = parser.parse_args()

suite = benchmark.get_benchmark_dict()[args.suite]()
task = suite.get_task(args.task_id)

bddl = (
    Path(get_libero_path("bddl_files"))
    / task.problem_folder
    / task.bddl_file
)

hdf5 = (
    Path(get_libero_path("datasets"))
    / task.problem_folder
    / task.bddl_file.replace(".bddl", "_demo.hdf5")
)

assert hdf5.exists(), hdf5

out = Path("data/demo_states_v2") / args.suite / f"task_{args.task_id:02d}"
out.mkdir(parents=True, exist_ok=True)

env = OffScreenRenderEnv(
    bddl_file_name=str(bddl),
    camera_heights=args.resolution,
    camera_widths=args.resolution,
    ignore_done=True,
)

records = []

try:
    env.reset()

    domain = env.env
    goals = domain.parsed_problem["goal_state"]

    print("Task:", task.language)
    print("Goals:", goals)

    with h5py.File(hdf5, "r") as f:

        demos = sorted(
            f["data"].keys(),
            key=lambda x: int(x.split("_")[-1])
        )

        for name in demos[:args.max_demos]:

            demo = f["data"][name]
            states = demo["states"][()]
            actions = demo["actions"][()]

            env.reset()

            state_dim = env.sim.get_state().flatten().size

            assert states.ndim == 2
            assert states.shape[1] == state_dim, (
                states.shape, state_dim
            )

            print("\nDemo:", name)
            print("States:", states.shape)
            print("Actions:", actions.shape)

            timeline = []

            # Restore saved states without executing actions.
            for t, state in enumerate(states):

                obs = env.set_init_state(state)

                values = [
                    bool(domain._eval_predicate(g))
                    for g in goals
                ]

                timeline.append({
                    "step": t,
                    "predicates": values,
                    "eef_pos": np.asarray(
                        obs["robot0_eef_pos"]
                    ).tolist(),
                    "gripper_qpos": np.asarray(
                        obs["robot0_gripper_qpos"]
                    ).tolist(),
                })

            demo_out = out / name
            demo_out.mkdir(parents=True, exist_ok=True)

            (demo_out / "timeline.json").write_text(
                json.dumps({
                    "task_id": args.task_id,
                    "task": task.language,
                    "demo": name,
                    "goals": goals,
                    "trajectory": timeline,
                }, indent=2)
            )

            matrix = np.asarray([
                row["predicates"]
                for row in timeline
            ], dtype=bool)

            print("Initial predicates:", matrix[0].tolist())
            print("Final predicates:", matrix[-1].tolist())

            selected = {0, len(states) - 1}

            for goal_id in range(len(goals)):

                positive = np.flatnonzero(
                    matrix[:, goal_id]
                )

                if len(positive) == 0:
                    print("WARNING: No positive:", goals[goal_id])
                    continue

                first_hit = int(positive[0])

                print(
                    "Goal:", goals[goal_id],
                    "First hit:", first_hit
                )

                # Transition-centered sampling.
                for offset in [-20, -8, -1, 0, 4, 12]:

                    step = first_hit + offset

                    if 0 <= step < len(states):
                        selected.add(step)


            # Stable-effect and transition-aware sampling.
            for goal_id in range(len(goals)):

                values = matrix[:, goal_id]

                stable_hits = [
                    t for t in range(4, len(values))
                    if values[t-4:t+1].all()
                ]

                if stable_hits:
                    stable_hit = stable_hits[0]

                    for offset in [-4, -1, 0, 5, 10]:
                        t = stable_hit + offset

                        if 0 <= t < len(states):
                            selected.add(t)

                transitions = [
                    t for t in range(1, len(values))
                    if values[t] != values[t-1]
                ]

                # Include both sides of physical transitions.
                for t in transitions:
                    selected.add(t-1)
                    selected.add(t)

            for step in sorted(selected):

                obs = env.set_init_state(states[step])

                values = [
                    bool(domain._eval_predicate(g))
                    for g in goals
                ]

                assert values == timeline[step]["predicates"]

                wire = build_wire_obs(
                    obs, task.language, args.resolution
                )

                main = wire["observation/image"]
                wrist = wire["observation/wrist_image"]

                assert main.shape[:2] == (
                    args.resolution, args.resolution
                )
                assert wrist.shape[:2] == main.shape[:2]

                prefix = demo_out / f"step_{step:05d}"

                main_path = str(prefix) + "_main.png"
                wrist_path = str(prefix) + "_wrist.png"

                Image.fromarray(main).save(main_path)
                Image.fromarray(wrist).save(wrist_path)

                records.append({
                    "task_id": args.task_id,
                    "task": task.language,
                    "demo": name,
                    "step": step,
                    "images": [main_path, wrist_path],
                    "goals": goals,
                    "predicates": values,
                    "eef_pos": timeline[step]["eef_pos"],
                    "gripper_qpos": timeline[step]["gripper_qpos"],
                    "source": str(hdf5),
                    "split": "pilot",
                })

finally:
    env.close()

with (out / "samples.jsonl").open("w") as f:
    for row in records:
        f.write(json.dumps(row) + "\n")

print("\n========== EXTRACTION RESULTS ==========")
print("Saved state samples:", len(records))
print("Resolution:", args.resolution)
print("Output:", out)
print("PASS: Demonstration state extraction")
