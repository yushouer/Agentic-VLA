import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import websocket_client_policy

from eval_skills import build_wire_obs


parser = argparse.ArgumentParser()

parser.add_argument("--port", type=int, required=True)
parser.add_argument("--model-tag", required=True)
parser.add_argument("--snapshots", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--max-episodes", type=int, default=0)

args = parser.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

assert not (out / "summary.json").exists()

paths = sorted(
    Path(args.snapshots).glob(
        "episode_*/recovery_start.npz"
    )
)

if args.max_episodes > 0:
    paths = paths[:args.max_episodes]

assert paths, "No recovery snapshots"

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

assert goals == [
    ["in", "cream_cheese_1", "basket_1_contain_region"],
    ["in", "butter_1", "basket_1_contain_region"]
]

client = websocket_client_policy.WebsocketClientPolicy(
    host="127.0.0.1",
    port=args.port
)


def predicates():
    return [
        bool(domain._eval_predicate(g))
        for g in goals
    ]


def policy_input(obs, prompt):

    wire = build_wire_obs(obs, prompt, 224)

    return {
        key: wire[key]
        for key in [
            "observation/image",
            "observation/wrist_image",
            "observation/state",
            "prompt"
        ]
    }


summaries = []

try:

    for path in paths:

        with np.load(path) as z:

            eid = int(z["init_state_id"])
            start_step = int(z["step"])
            budget = int(z["remaining_budget"])
            prompt = str(z["instruction"].item())

            env.seed(42 + eid)
            env.reset()

            obs = env.set_init_state(
                z["sim_state"]
            )

            restored_input = policy_input(obs, prompt)

            assert predicates() == [False, True]

            state_error = float(
                np.max(np.abs(
                    restored_input["observation/state"]
                    - z["state"]
                ))
            )

            main_mae = float(
                np.abs(
                    restored_input["observation/image"]
                    .astype(np.float32)
                    - z["image"].astype(np.float32)
                ).mean()
            )

            wrist_mae = float(
                np.abs(
                    restored_input["observation/wrist_image"]
                    .astype(np.float32)
                    - z["wrist_image"].astype(np.float32)
                ).mean()
            )

        print({
            "episode": eid,
            "budget": budget,
            "state_restore_error": state_error,
            "main_image_mae": main_mae,
            "wrist_image_mae": wrist_mae
        }, flush=True)

        # Reject inconsistent simulator restoration.
        assert state_error <= 2e-3, state_error

        assert main_mae < 2.0, main_mae
        assert wrist_mae < 2.0, wrist_mae

        queue = deque()

        cheese_streak = 0
        task_streak = 0

        first_raw_hit = None
        first_restored = None

        butter_preserved = True

        infer_times = []
        trace = []

        start = time.perf_counter()

        for local_step in range(1, budget + 1):

            if not queue:

                inp = policy_input(obs, prompt)

                t0 = time.perf_counter()

                result = client.infer(inp)

                infer_times.append(
                    time.perf_counter() - t0
                )

                actions = np.asarray(result["actions"])

                assert actions.ndim == 2
                assert actions.shape[-1] == 7
                assert len(actions) >= 5
                assert np.isfinite(actions).all()

                queue.extend(actions[:5])

            action = np.asarray(queue.popleft())

            obs, reward, done, info = env.step(
                action.tolist()
            )

            values = predicates()

            butter_preserved &= values[1]

            if values[0] and first_raw_hit is None:
                first_raw_hit = local_step

            cheese_streak = (
                cheese_streak + 1
                if values[0] else 0
            )

            if (
                cheese_streak >= 5
                and first_restored is None
            ):
                first_restored = local_step

            task_streak = (
                task_streak + 1
                if all(values) else 0
            )

            trace.append({
                "local_step": local_step,
                "global_step": start_step + local_step,
                "predicates": values,
                "action": action.tolist()
            })

            if task_streak >= 5:
                break

        summary = {
            "model": args.model_tag,
            "init_state_id": eid,
            "snapshot": str(path),
            "budget": budget,
            "steps": local_step,
            "first_raw_hit": first_raw_hit,
            "stable_goal_restored": (
                first_restored is not None
            ),
            "recovery_steps": first_restored,
            "recovery_success": task_streak >= 5,
            "butter_preserved": bool(butter_preserved),
            "clean_recovery_success": bool(
                task_streak >= 5
                and butter_preserved
            ),
            "final_predicates": predicates(),
            "state_restore_error": state_error,
            "main_image_mae": main_mae,
            "wrist_image_mae": wrist_mae,
            "policy_calls": len(infer_times),
            "mean_inference_sec": float(
                np.mean(infer_times)
            ),
            "wall_time_sec": (
                time.perf_counter() - start
            )
        }

        summaries.append(summary)

        (out / f"init_{eid:02d}.json").write_text(
            json.dumps({
                "summary": summary,
                "trajectory": trace
            }, indent=2)
        )

        print("EPISODE RESULT:", summary, flush=True)

finally:
    env.close()

n = len(summaries)

metrics = {
    "model": args.model_tag,
    "episodes": n,
    "goal_restored": sum(
        r["stable_goal_restored"] for r in summaries
    ),
    "recovery_success": sum(
        r["recovery_success"] for r in summaries
    ),
    "clean_recovery_success": sum(
        r["clean_recovery_success"] for r in summaries
    ),
    "butter_preserved": sum(
        r["butter_preserved"] for r in summaries
    ),
    "episodes_detail": summaries
}

(out / "summary.json").write_text(
    json.dumps(metrics, indent=2)
)

print("\n========== SNAPSHOT RECOVERY RESULTS ==========")
print(json.dumps(metrics, indent=2))
