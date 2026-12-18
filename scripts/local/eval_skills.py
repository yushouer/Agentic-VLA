import argparse
import collections
import json
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import websocket_client_policy

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0, str(ROOT / "examples/libero")
)

from libero_eval_client import build_wire_obs


TASK_ID = 1
SEED = 42
MAX_STEPS = 520
REPLAN_STEPS = 5
STABLE_STEPS = 5

SKILLS = {
    "A": {
        "prompt": "put both the cream cheese box and the butter in the basket",
        "target": "all",
    },
    "B": {
        "prompt": "put the cream cheese box in the basket",
        "target": "cream_cheese",
    },
    "C": {
        "prompt": "put the butter in the basket",
        "target": "butter",
    },
}


def evaluate(args):

    np.random.seed(SEED)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    task = suite.get_task(TASK_ID)
    initial_states = suite.get_task_init_states(TASK_ID)

    assert args.trials <= len(initial_states)

    bddl = (
        Path(get_libero_path("bddl_files"))
        / task.problem_folder
        / task.bddl_file
    )

    print("Task:", task.language)
    print("BDDL:", bddl)

    client = websocket_client_policy.WebsocketClientPolicy(
        "127.0.0.1", 8002
    )

    summary = []

    for group in args.groups:

        skill = SKILLS[group]

        env = OffScreenRenderEnv(
            bddl_file_name=str(bddl),
            camera_heights=256,
            camera_widths=256,
            ignore_done=True,
        )

        domain = env.env

        goals = domain.parsed_problem["goal_state"]

        print("\nGroup:", group)
        print("Prompt:", skill["prompt"])
        print("Goal predicates:", goals)

        assert len(goals) == 2, goals

        if skill["target"] == "all":
            selected = list(range(len(goals)))
        else:
            selected = [
                i for i, goal in enumerate(goals)
                if skill["target"] in str(goal).lower()
            ]

            assert len(selected) == 1, (
                skill["target"], goals
            )

        try:

            for episode in range(args.trials):

                env.seed(SEED + episode)
                env.reset()

                obs = env.set_init_state(
                    initial_states[episode]
                )

                for _ in range(10):
                    obs, _, _, _ = env.step(
                        [0.0] * 6 + [-1.0]
                    )

                queue = collections.deque()

                stable = 0
                success = False
                first_hit = None

                traces = []
                frames = []

                start = time.perf_counter()

                for step in range(1, MAX_STEPS + 1):

                    wire = build_wire_obs(
                        obs,
                        skill["prompt"],
                        224,
                    )

                    # Only VLA inputs.
                    # No GT labels are sent to policy.
                    policy_input = {
                        key: wire[key]
                        for key in [
                            "observation/image",
                            "observation/wrist_image",
                            "observation/state",
                            "prompt",
                        ]
                    }

                    frames.append(
                        np.concatenate([
                            wire["observation/image"],
                            wire["observation/wrist_image"],
                        ], axis=1)
                    )

                    if not queue:

                        actions = client.infer(
                            policy_input
                        )["actions"]

                        assert len(actions) >= REPLAN_STEPS

                        queue.extend(
                            actions[:REPLAN_STEPS]
                        )

                    action = np.asarray(queue.popleft())

                    obs, _, done, _ = env.step(
                        action.tolist()
                    )

                    values = [
                        bool(domain._eval_predicate(goal))
                        for goal in goals
                    ]

                    target_ok = all(
                        values[i] for i in selected
                    )

                    if target_ok:
                        stable += 1

                        if first_hit is None:
                            first_hit = step
                    else:
                        stable = 0

                    traces.append({
                        "step": step,
                        "action": action.tolist(),
                        "predicates": values,
                        "target_ok": target_ok,
                        "task_done": bool(done),
                        "eef_pos": np.asarray(
                            obs["robot0_eef_pos"]
                        ).tolist(),
                        "gripper_qpos": np.asarray(
                            obs["robot0_gripper_qpos"]
                        ).tolist(),
                    })

                    if stable >= STABLE_STEPS:
                        success = True
                        break

                # Preserve final observation.
                wire = build_wire_obs(
                    obs, skill["prompt"], 224
                )

                frames.append(np.concatenate([
                    wire["observation/image"],
                    wire["observation/wrist_image"],
                ], axis=1))

                elapsed = time.perf_counter() - start

                record = {
                    "group": group,
                    "episode": episode,
                    "task_id": TASK_ID,
                    "seed": SEED + episode,
                    "init_state_id": episode,
                    "prompt": skill["prompt"],
                    "goals": goals,
                    "selected": selected,
                    "success": success,
                    "first_hit": first_hit,
                    "steps": step,
                    "final_predicates": values,
                    "latency_sec": round(elapsed, 3),
                }

                prefix = out / f"{group}_ep{episode:02d}"

                with prefix.with_suffix(".json").open("w") as f:
                    json.dump({
                        "summary": record,
                        "trajectory": traces,
                    }, f, indent=2)

                imageio.mimwrite(
                    str(prefix.with_suffix(".mp4")),
                    frames,
                    fps=10,
                )

                summary.append(record)

                with (out / "summary.jsonl").open("a") as f:
                    f.write(json.dumps(record) + "\n")

                print(json.dumps(record), flush=True)

        finally:
            env.close()

    print("\n========== SKILL RESULTS ==========")

    for group in args.groups:
        rows = [
            r for r in summary
            if r["group"] == group
        ]

        successes = sum(r["success"] for r in rows)

        print(
            group,
            f"{successes}/{len(rows)}",
            f"SR={successes / len(rows):.1%}",
            f"Mean steps={np.mean([r['steps'] for r in rows]):.1f}",
        )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--groups",
        nargs="+",
        choices=list(SKILLS),
        default=["A", "B", "C"],
    )

    parser.add_argument(
        "--trials", type=int, default=5
    )

    parser.add_argument(
        "--out", required=True
    )

    evaluate(parser.parse_args())
