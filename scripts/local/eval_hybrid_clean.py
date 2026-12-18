import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import websocket_client_policy

from eval_skills import build_wire_obs


parser = argparse.ArgumentParser()
parser.add_argument(
    "--no-perturbation",
    action="store_true"
)
parser.add_argument("--trials", type=int, default=3)
parser.add_argument("--out", required=True)
parser.add_argument(
    "--mode",
    choices=[
        "full_retry",
        "local_first",
        "delayed_local",
        "delayed_refresh"
    ],
    default="full_retry"
)
parser.add_argument(
    "--local-budget",
    type=int,
    default=180
)
parser.add_argument("--init-start", type=int, default=5)
args = parser.parse_args()
assert args.init_start >= 0
assert args.mode == "full_retry"
assert args.local_budget > 0

TASK_ID = 1
MAX_STEPS = 520
REPLAN_STEPS = 5
STABLE_STEPS = 5

OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

suite = benchmark.get_benchmark_dict()["libero_10"]()
task = suite.get_task(TASK_ID)
initial_states = suite.get_task_init_states(TASK_ID)

bddl = (
    Path(get_libero_path("bddl_files"))
    / task.problem_folder
    / task.bddl_file
)

client = websocket_client_policy.WebsocketClientPolicy(
    host="127.0.0.1",
    port=8002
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
], goals


def predicates():
    return [
        bool(domain._eval_predicate(g))
        for g in goals
    ]


def find_object_joint(object_name):

    candidates = []

    for name in env.sim.model.joint_names:

        if object_name not in name:
            continue

        qpos = np.asarray(
            env.sim.data.get_joint_qpos(name)
        )

        if qpos.shape == (7,):
            candidates.append(name)

    assert len(candidates) == 1, candidates

    return candidates[0]


def save_observation(obs, folder, step, tag, values):

    wire = build_wire_obs(
        obs, task.language, 448
    )

    images = []

    for view, key in [
        ("main", "observation/image"),
        ("wrist", "observation/wrist_image")
    ]:

        path = folder / f"{step:04d}_{tag}_{view}.png"

        Image.fromarray(wire[key]).save(path)

        images.append(str(path))

    return {
        "step": step,
        "tag": tag,
        "images": images,
        "predicates": values,
        "eef_pos": np.asarray(
            obs["robot0_eef_pos"]
        ).tolist(),
        "gripper_qpos": np.asarray(
            obs["robot0_gripper_qpos"]
        ).tolist()
    }


summaries = []

try:

    assert args.init_start + args.trials <= len(initial_states)

    for episode in range(
        args.init_start,
        args.init_start + args.trials
    ):

        folder = OUT / f"episode_{episode:02d}"
        folder.mkdir(exist_ok=False)

        env.seed(42 + episode)
        env.reset()

        obs = env.set_init_state(
            initial_states[episode]
        )

        for _ in range(10):
            obs, _, _, _ = env.step(
                [0.0] * 6 + [-1.0]
            )

        joint = find_object_joint("cream_cheese_1")

        original_pose = np.asarray(
            env.sim.data.get_joint_qpos(joint)
        ).copy()

        assert predicates() == [False, False]

        queue = deque()

        import os
        from agent_core.hybrid_controller import HybridPlanner, HybridController

        variant = os.environ["ORACLE_VARIANT"]
        assert variant in ["A", "B0", "B", "C"]

        planner = HybridPlanner(
            oracle=(variant != "C"),
            enabled=(variant != "A"),
            stable_steps=5
        )

        hybrid = (
            HybridController(folder.name, planner)
            if variant == "C"
            else None
        )

        active_policy = "base"
        active_client = client
        recovery_client = None


        active_prompt = task.language

        local_prompt = (
            "put the cream cheese box in the basket"
        )

        local_active = False
        local_start = None

        butter_streak = 0
        first_butter_stable_step = None
        delayed_started = False

        prompt_events = [{
            "step": 0,
            "prompt": active_prompt,
            "reason": "initial_task"
        }]

        injected = False
        injection_step = None
        injection_valid = False

        first_restored_step = None
        restored_streak = 0
        cream_streak = 0
        task_streak = 0

        harvest_start = None
        harvest_records = []
        harvest_initial_state = None

        normal_states = {}
        trace = []
        frames = []

        start = time.perf_counter()

        print("\n========== EPISODE", episode, "==========")
        print("Object free joint:", joint)

        for step in range(MAX_STEPS + 1):

            values = predicates()

            if args.no_perturbation:
                normal_states[int(step)] = [
                    bool(v) for v in values
                ]

            # Record the pre-intervention observation.
            if variant != "C":
                planner.observe(step, values)


            cream_streak = (
                cream_streak + 1 if values[0] else 0
            )

            object_pose = np.asarray(
                env.sim.data.get_joint_qpos(joint)
            ).copy()

            eef = np.asarray(obs["robot0_eef_pos"])

            distance = float(
                np.linalg.norm(eef - object_pose[:3])
            )

            # Oracle trigger for experimental intervention only.
            if (
                not args.no_perturbation
                and not injected
                and cream_streak >= STABLE_STEPS
                and not values[1]
                and distance > 0.15
            ):

                before = values.copy()

                frames.append(save_observation(
                    obs, folder, step,
                    "before_perturbation", before
                ))

                displacement = float(
                    np.linalg.norm(
                        original_pose[:3] - object_pose[:3]
                    )
                )

                # Modify only the target object's free joint.
                env.sim.data.set_joint_qpos(
                    joint, original_pose
                )

                env.sim.data.set_joint_qvel(
                    joint, np.zeros(6)
                )

                env.sim.forward()

                # Refresh observations without resetting the episode.
                obs = env.set_init_state(
                    env.sim.get_state().flatten()
                )

                after = predicates()

                injection_valid = (
                    before == [True, False]
                    and after == [False, False]
                    and displacement > 0.05
                )

                injected = True
                injection_step = step

                # Controlled oracle-triggered cache flush.
                queue.clear()

                if (
                    injection_valid
                    and args.mode == "local_first"
                ):

                    active_prompt = local_prompt
                    local_active = True
                    local_start = step

                    event = {
                        "step": step,
                        "prompt": active_prompt,
                        "reason": "goal_regression"
                    }

                    prompt_events.append(event)

                    print(
                        "PROMPT SWITCH:", event,
                        flush=True
                    )

                cream_streak = 0
                task_streak = 0
                restored_streak = 0

                frames.append(save_observation(
                    obs, folder, step,
                    "after_perturbation", after
                ))

                event = {
                    "event": "object_displacement",
                    "step": step,
                    "before": before,
                    "after": after,
                    "displacement_m": displacement,
                    "valid": injection_valid
                }

                (folder / "perturbation.json").write_text(
                    json.dumps(event, indent=2)
                )

                print("PERTURBATION:", event, flush=True)

                values = after

            if injected:

                restored_streak = (
                    restored_streak + 1
                    if values[0] else 0
                )

                if (
                    restored_streak >= STABLE_STEPS
                    and first_restored_step is None
                ):

                    first_restored_step = step

                    if local_active:

                        local_active = False
                        active_prompt = task.language
                        queue.clear()

                        event = {
                            "step": step,
                            "prompt": active_prompt,
                            "reason": "local_goal_restored"
                        }

                        prompt_events.append(event)

                        print(
                            "PROMPT SWITCH:", event,
                            flush=True
                        )

                    frames.append(save_observation(
                        obs, folder, step,
                        "restored", values
                    ))

                    print(
                        "RESTORED:", step,
                        "recovery_steps:",
                        step - injection_step
                    )

            if injected and injection_valid:

                butter_streak = (
                    butter_streak + 1 if values[1] else 0
                )

                if (
                    butter_streak >= STABLE_STEPS
                    and first_butter_stable_step is None
                ):
                    first_butter_stable_step = step

                    print(
                        "BUTTER STABLE:", step,
                        flush=True
                    )

                if (
                    args.mode in [
                        "delayed_local",
                        "delayed_refresh"
                    ]
                    and not delayed_started
                    and first_restored_step is None
                    and butter_streak >= STABLE_STEPS
                    and not values[0]
                    and step < MAX_STEPS
                ):

                    delayed_started = True

                    queue.clear()

                    if args.mode == "delayed_local":

                        active_prompt = local_prompt
                        local_active = True
                        local_start = step
                        reason = "stage_aware_recovery"

                    else:

                        active_prompt = task.language
                        reason = "stage_boundary_refresh"

                    event = {
                        "step": step,
                        "prompt": active_prompt,
                        "reason": reason
                    }

                    prompt_events.append(event)

                    frames.append(save_observation(
                        obs, folder, step,
                        "stage_boundary", values
                    ))

                    print(
                        "DELAYED RECOVERY:", event,
                        flush=True
                    )

            task_streak = (
                task_streak + 1 if all(values) else 0
            )

            if (
                injection_valid
                and harvest_start is None
                and first_restored_step is None
                and butter_streak >= STABLE_STEPS
                and values == [False, True]
                and step < MAX_STEPS
            ):

                harvest_start = step

                harvest_initial_state = (
                    env.sim.get_state().flatten().copy()
                )

                print(
                    "RECOVERY HARVEST START:",
                    step,
                    values,
                    flush=True
                )

            if step % 5 == 0:
                frames.append(save_observation(
                    obs, folder, step,
                    "regular", values
                ))

            if task_streak >= STABLE_STEPS:
                break

            if step == MAX_STEPS:
                break

            if (
                local_active
                and step - local_start >= args.local_budget
            ):

                local_active = False
                active_prompt = task.language
                queue.clear()

                event = {
                    "step": step,
                    "prompt": active_prompt,
                    "reason": "local_recovery_timeout"
                }

                prompt_events.append(event)

                print(
                    "PROMPT SWITCH:", event,
                    flush=True
                )

            # Use the latest state after any intervention.
            if hybrid is not None:
                hybrid.tick(
                    step,
                    predicates(),
                    lambda: (build_wire_obs(obs, active_prompt, 224))
                )

            desired_policy = planner.decide(
                step, predicates()
            )

            if desired_policy != active_policy:

                discarded = len(queue)
                queue.clear()

                if (
                    desired_policy == "recovery"
                    and variant != "B0"
                ):

                    if recovery_client is None:

                        recovery_client = (
                            websocket_client_policy
                            .WebsocketClientPolicy(
                                host="127.0.0.1",
                                port=8004
                            )
                        )

                    active_client = recovery_client

                else:

                    active_client = client

                switch = {
                    "step": int(step),
                    "from": active_policy,
                    "to": desired_policy,
                    "discarded_actions": discarded,
                    "predicates": predicates()
                }

                planner.switches.append(switch)

                print(
                    "POLICY SWITCH:",
                    switch,
                    flush=True
                )

                active_policy = desired_policy

                if hybrid is not None:
                    hybrid.on_switch()

            if not queue:

                wire = build_wire_obs(
                    obs, active_prompt, 224
                )

                policy_input = {
                    key: wire[key]
                    for key in [
                        "observation/image",
                        "observation/wrist_image",
                        "observation/state",
                        "prompt"
                    ]
                }

                actions = active_client.infer(
                    policy_input
                )["actions"]

                queue.extend(
                    actions[:REPLAN_STEPS]
                )

            action = np.asarray(queue.popleft())

            assert action.shape == (7,)

            capture = harvest_start is not None

            if capture:

                dense_wire = build_wire_obs(
                    obs, active_prompt, 224
                )

                record = {
                    "step": step,
                    "image": np.asarray(
                        dense_wire["observation/image"]
                    ).copy(),
                    "wrist_image": np.asarray(
                        dense_wire["observation/wrist_image"]
                    ).copy(),
                    "state": np.asarray(
                        dense_wire["observation/state"]
                    ).copy(),
                    "action": action.copy(),
                    "pre_predicates": values.copy()
                }

                assert record["action"].shape == (7,)
                assert record["image"].shape == (224, 224, 3)
                assert record["wrist_image"].shape == (224, 224, 3)

            obs, reward, done, _ = env.step(
                action.tolist()
            )

            if capture:
                record["post_predicates"] = predicates()
                harvest_records.append(record)

            trace.append({
                "step": step + 1,
                "action": action.tolist(),
                "predicates": predicates(),
                "reward": float(reward),
                "done": bool(done),
                "post_perturbation": injected,
                "active_prompt": active_prompt
            })

        success = task_streak >= STABLE_STEPS

        frames.append(save_observation(
            obs, folder, step,
            "final", predicates()
        ))

        summary = {
            "episode": episode,
            "init_state_id": episode,
            "mode": args.mode,
            "prompt_events": prompt_events,
            "local_budget": args.local_budget,
            "first_butter_stable_step":
                first_butter_stable_step,
            "delayed_started": delayed_started,
            "local_phase_success": any(
                e["reason"] == "local_goal_restored"
                for e in prompt_events
            ),
            "injected": injected,
            "injection_valid": injection_valid,
            "injection_step": injection_step,
            "first_restored_step": first_restored_step,
            "recovery_steps": (
                first_restored_step - injection_step
                if first_restored_step is not None
                else None
            ),
            "task_success": success,
            "recovery_success": (
                injection_valid
                and first_restored_step is not None
                and success
            ),
            "final_predicates": predicates(),
            "steps": step,
            "latency_sec": time.perf_counter() - start
        }

        (folder / "trajectory.json").write_text(
            json.dumps({
                "summary": summary,
                "trajectory": trace,
                "frames": frames
            }, indent=2)
        )

        planner.finalize(
            step=summary["steps"],
            success=summary["task_success"],
            values=summary["final_predicates"]
        )

        if args.no_perturbation:

            (folder / "normal_states.json").write_text(
                json.dumps(normal_states, indent=2)
            )

        summary["variant"] = variant

        if hybrid is not None:

            summary["hybrid_controller"] = hybrid.finish()

            (folder / "hybrid_controller.json").write_text(
                json.dumps(
                    summary["hybrid_controller"],
                    indent=2
                )
            )

        summary["oracle_controller"] = planner.report()

        (folder / "oracle_controller.json").write_text(
            json.dumps(
                planner.report(),
                indent=2
            )
        )

        summary["harvest_start"] = harvest_start
        summary["harvest_frames"] = len(harvest_records)
        summary["teacher_candidate"] = False
        summary["butter_preserved"] = None

        if harvest_records:

            arrays = {
                "steps": np.asarray([
                    r["step"] for r in harvest_records
                ], dtype=np.int32),

                "image": np.stack([
                    r["image"] for r in harvest_records
                ]),

                "wrist_image": np.stack([
                    r["wrist_image"] for r in harvest_records
                ]),

                "state": np.stack([
                    r["state"] for r in harvest_records
                ]).astype(np.float32),

                "actions": np.stack([
                    r["action"] for r in harvest_records
                ]).astype(np.float32),

                "pre_predicates": np.asarray([
                    r["pre_predicates"]
                    for r in harvest_records
                ], dtype=bool),

                "post_predicates": np.asarray([
                    r["post_predicates"]
                    for r in harvest_records
                ], dtype=bool),

                "initial_sim_state": harvest_initial_state
            }

            assert np.all(
                np.diff(arrays["steps"]) == 1
            )

            assert np.array_equal(
                arrays["pre_predicates"][1:],
                arrays["post_predicates"][:-1]
            )

            assert arrays["pre_predicates"][0].tolist() == [
                False, True
            ]

            stable_final = (
                len(harvest_records) >= STABLE_STEPS
                and arrays["post_predicates"][
                    -STABLE_STEPS:
                ].all()
            )

            butter_preserved = bool(
                arrays["pre_predicates"][:, 1].all()
                and arrays["post_predicates"][:, 1].all()
            )

            summary["butter_preserved"] = butter_preserved

            summary["teacher_candidate"] = bool(
                summary["recovery_success"]
                and stable_final
            )

            np.savez_compressed(
                folder / "recovery_segment.npz",
                **arrays
            )

            print(
                "HARVEST:",
                {
                    "frames": len(harvest_records),
                    "state_shape": arrays["state"].shape,
                    "action_shape": arrays["actions"].shape,
                    "teacher_candidate":
                        summary["teacher_candidate"],
                    "butter_preserved": butter_preserved
                },
                flush=True
            )

        summary["instruction"] = task.language

        # Rewrite summary with harvest metadata.
        (folder / "trajectory.json").write_text(
            json.dumps({
                "summary": summary,
                "trajectory": trace,
                "frames": frames
            }, indent=2)
        )

        summaries.append(summary)

        print("EPISODE RESULT:", summary, flush=True)

finally:
    env.close()

valid = [
    s for s in summaries
    if s["injection_valid"]
]

result = {
    "trials": len(summaries),
    "valid_perturbations": len(valid),
    "goal_restored": sum(
        s["first_restored_step"] is not None
        for s in valid
    ),
    "recovery_success": sum(
        s["recovery_success"] for s in valid
    ),
    "episodes": summaries
}

(OUT / "summary.json").write_text(
    json.dumps(result, indent=2)
)

print("\n========== PERTURBATION SUMMARY ==========")
print(json.dumps(result, indent=2))
