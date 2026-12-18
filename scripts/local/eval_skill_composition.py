import argparse
import collections
import json
import time

from eval_skills import (
    ROOT,
    SKILLS,
    TASK_ID,
    SEED,
    MAX_STEPS,
    REPLAN_STEPS,
    STABLE_STEPS,
    benchmark,
    get_libero_path,
    OffScreenRenderEnv,
    websocket_client_policy,
    build_wire_obs,
    np,
    Path,
)

parser = argparse.ArgumentParser()
parser.add_argument("--groups", nargs="+", choices=["D", "E"],
                    default=["D", "E"])
parser.add_argument("--trials", type=int, default=5)
args = parser.parse_args()

out = ROOT / "results/day03/skill_composition"
out.mkdir(parents=True, exist_ok=True)

suite = benchmark.get_benchmark_dict()["libero_10"]()
task = suite.get_task(TASK_ID)
initial_states = suite.get_task_init_states(TASK_ID)

bddl = (
    Path(get_libero_path("bddl_files"))
    / task.problem_folder
    / task.bddl_file
)

client = websocket_client_policy.WebsocketClientPolicy(
    "127.0.0.1", 8002
)

rows = []

for group in args.groups:
    for episode in range(args.trials):

        np.random.seed(SEED + episode)

        env = OffScreenRenderEnv(
            bddl_file_name=str(bddl),
            camera_heights=256,
            camera_widths=256,
            ignore_done=True,
        )

        try:
            domain = env.env
            goals = domain.parsed_problem["goal_state"]

            env.seed(SEED + episode)
            env.reset()
            obs = env.set_init_state(initial_states[episode])

            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

            queue = collections.deque()

            stage = 1
            stage1_steps = None
            stage2_steps = None
            stable = 0
            valid = True
            success = False
            regressions = 0
            trace = []
            previous_cream = False

            start = time.perf_counter()

            for step in range(1, MAX_STEPS + 1):

                if stage == 1:
                    prompt = SKILLS["B"]["prompt"]
                elif group == "D":
                    prompt = SKILLS["C"]["prompt"]
                else:
                    prompt = SKILLS["B"]["prompt"]

                if not queue:
                    wire = build_wire_obs(obs, prompt, 224)

                    policy_input = {
                        k: wire[k]
                        for k in [
                            "observation/image",
                            "observation/wrist_image",
                            "observation/state",
                            "prompt",
                        ]
                    }

                    actions = client.infer(policy_input)["actions"]
                    queue.extend(actions[:REPLAN_STEPS])

                action = np.asarray(queue.popleft())
                obs, _, _, _ = env.step(action.tolist())

                values = [
                    bool(domain._eval_predicate(g))
                    for g in goals
                ]

                cream, butter = values

                if previous_cream and not cream:
                    regressions += 1

                previous_cream = cream

                trace.append({
                    "step": step,
                    "stage": stage,
                    "prompt": prompt,
                    "action": action.tolist(),
                    "predicates": values,
                    "eef_pos": np.asarray(
                        obs["robot0_eef_pos"]
                    ).tolist(),
                    "gripper_qpos": np.asarray(
                        obs["robot0_gripper_qpos"]
                    ).tolist(),
                })

                if stage == 1:
                    stable = stable + 1 if cream else 0

                    if stable >= STABLE_STEPS:

                        stage1_steps = step

                        if butter:
                            valid = False
                            print("Invalid: butter already placed")
                            break

                        stage = 2
                        stable = 0

                        # Discard actions from previous skill.
                        queue.clear()

                        print(
                            f"{group} ep{episode}: "
                            f"Switch at step {step}",
                            flush=True,
                        )

                else:
                    stable = stable + 1 if all(values) else 0

                    if stable >= STABLE_STEPS:
                        success = True
                        stage2_steps = step - stage1_steps
                        break

            record = {
                "group": group,
                "episode": episode,
                "init_state_id": episode,
                "valid": valid,
                "success": success,
                "stage1_steps": stage1_steps,
                "stage2_steps": stage2_steps,
                "total_steps": step,
                "regressions": regressions,
                "final_predicates": values,
                "latency_sec": round(
                    time.perf_counter() - start, 3
                ),
            }

            path = out / f"{group}_ep{episode:02d}.json"

            path.write_text(json.dumps({
                "summary": record,
                "trajectory": trace,
            }, indent=2))

            rows.append(record)
            print(json.dumps(record), flush=True)

        finally:
            env.close()

print("\n========== COMPOSITION RESULTS ==========")

for group in args.groups:
    selected = [r for r in rows if r["group"] == group]
    valid = [r for r in selected if r["valid"]]
    switched = [r for r in valid if r["stage1_steps"] is not None]
    successful = [r for r in valid if r["success"]]

    print(
        group,
        "Valid:", len(valid),
        "Switched:", len(switched),
        "Success:", f"{len(successful)}/{len(valid)}",
        "Mean total steps:",
        round(np.mean([r["total_steps"] for r in valid]), 1)
        if valid else None,
        "Mean successful stage2 steps:",
        round(np.mean([r["stage2_steps"] for r in successful]), 1)
        if successful else None,
    )
