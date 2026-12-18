# Agentic VLA: Asynchronous Monitoring & Closed-Loop Recovery

A hierarchical robot manipulation system built on **VoLoAgent, Qwen2.5-VL-3B, and π0.5**, combining long-horizon task decomposition, temporal state memory, asynchronous failure diagnosis, and stage-aware policy recovery in LIBERO simulation.

`Python` · `PyTorch` · `JAX` · `LoRA` · `MuJoCo` · `LeRobot` · `WebSocket`

## Demo

<p align="center">
  <img src="assets/closed_loop_recovery.gif" width="800" alt="Recorded recovery policy execution with dual-camera observations and goal states">
</p>

<p align="center">
  <a href="assets/agentic_vla_demo.mp4"><strong>Full Demo Video (1080p)</strong></a> · <a href="assets/demo_preview.png">Preview</a>
</p>

**Task:** Place the cream cheese box and butter in a basket. After a controlled displacement invalidates a completed goal, the VLM diagnoses the regression asynchronously. The controller records a pending recovery, waits for the remaining goal to be satisfied, discards stale actions, and switches to a recovery-specialized VLA policy. The final goal states are verified in simulation.

The video shows a successful development rollout, not an aggregate success-rate improvement.

## Architecture

```mermaid
flowchart TD
    T[Task instruction] --> P[Task decomposition / goal representation]
    P --> R[Stage-aware recovery planner]
    O[Multi-view RGB + robot state] --> V[Fast system: pi0.5 action policy]
    V --> A[Action chunk queue]
    A --> E[LIBERO environment]
    E --> O
    O --> F[Fast memory: recent observations / keyframes]
    F --> J[Slow system: Qwen2.5-VL + LoRA]
    J --> M[Slow memory: goal state / pending recovery]
    M --> R
    G[Simulator-assisted stage gate / verification] --> R
    R -->|Switch policy and flush stale actions| V
```

The fast system continues action execution while the slow system processes visual evidence. The controller rejects stale or duplicate diagnoses and schedules recovery at an appropriate task boundary. Simulator predicates assist stage gating and terminal verification in the hybrid prototype.

## Key Contributions

- **Data engineering:** Replay LIBERO HDF5 demonstrations, extract predicate-aligned multi-view observations, mine hard negatives and goal transitions, and augment failure supervision with controlled perturbations. Use episode-level splits, trajectory quality checks, and relation-conditioned label balancing.
- **Multitask VLM training:** Fine-tune Qwen2.5-VL-3B with LoRA on spatial VQA, temporal state verification, structured memory reasoning, and failure diagnosis. Mask non-assistant tokens during SFT and audit visual-token alignment.
- **Hierarchical planning and memory:** Decompose task instructions into subgoals, maintain a bounded observation buffer and persistent goal/event memory, and track goal regression and pending recovery. Use temporal keyframes as evidence rather than relying only on the latest image.
- **Closed-loop recovery:** Collect successful recovery trajectories, convert aligned observations and actions to LeRobot format, and fine-tune π0.5 with LoRA. Dispatch recovery policies through stage-aware switching and action-cache invalidation.
- **Asynchronous orchestration:** Separate VLM diagnosis from VLA execution, use a latest-only request queue, and guard delayed results with episode and policy-generation checks.

## Data & Training

| Component | Configuration |
|---|---|
| Agent SFT dataset (V4) | 6,613 samples: 4,457 train / 1,170 dev / 986 test |
| SFT supervision | Spatial VQA / temporal judge / memory reasoning / failure diagnosis |
| Agent training | 2,400 sampled instances, 300 optimizer steps; Qwen2.5-VL-3B LoRA |
| Recovery dataset | 7 successful recovery segments, 1,579 aligned frames |
| Recovery training | π0.5 LoRA initialized from the official LIBERO checkpoint |
| Trainable parameters | VLM: 29.93M (0.79%); VLA: 49.99M (1.47%) |
| Hardware | 2 × RTX 4090 (24 GB each) |

## Evaluation

| Experiment | Baseline | Proposed |
|---|---:|---:|
| Recovery success on paired development snapshots | 3/10 (30%) | **7/10 (70%)** |
| Regression-event detection, 54-query budget (development) | 1/10 (10%) | **5/10 (50%)** |
| Independent perturbed task success | 5/15 (33.3%) | 5/15 (33.3%) |
| Clean hybrid rollouts | — | 5/5 successful; 0 recovery switches |

The snapshot comparison controls recovery start states and remaining action budgets. The event-detection comparison uses matched request counts and simulator-assisted historical anchors. These are small, task-specific development evaluations.

**Limitations:** End-to-end recovery under perturbations remains challenging. The hybrid system did not improve aggregate success over the base policy in the independent 15-trial evaluation; none of its five switched episodes succeeded in that evaluation. The controller still uses privileged simulator information for selected operations. Real-robot transfer, broader task generalization, and statistical significance have not been established.

## Repository Guide

| Path | Purpose |
|---|---|
| `data_pipeline/` | Demonstration replay, quality audit, multitask data and recovery data processing |
| `training/` | Multimodal collation, balanced sampling, LoRA SFT, counterfactual and replay evaluation |
| `agent_core/` | State memory, recovery planning and hybrid asynchronous control |
| `scripts/local/eval_hybrid_agent.py` | Integrated closed-loop simulation evaluation |
| `scripts/local/render_agent_demo.py` | Offline demo rendering from recorded trajectories |
| `vlm_orchestrator/` | Upstream VoLoAgent orchestration and policy interfaces |
| `assets/` | Demo video, GIF and preview |

## Running the Project

The development setup uses separate environments for OpenPI, LIBERO, the VoLoAgent proxy, and Qwen2.5-VL to avoid dependency conflicts. Model weights, datasets and experiment logs are stored locally and are not bundled here.

From the repository root, with the local environments and checkpoints configured:

```bash
# Start the base pi0.5 policy server (local configuration)
bash scripts/local/start_pi05_server.sh
```

In another terminal:

```bash
# Inspect the integrated evaluator's options
.venv-libero/bin/python scripts/local/eval_hybrid_agent.py --help
```

The hybrid evaluation additionally requires the local recovery-policy and VLM services. The recorded demo can be regenerated without GPU inference when the corresponding episode artifacts are available:

```bash
CUDA_VISIBLE_DEVICES="" .venv-libero/bin/python scripts/local/render_agent_demo.py
```

These are local development entry points, not a verified clean-install recipe.

## Acknowledgements

This project extends [VoLoAgent](https://github.com/NVlabs/VoLoAgent) and builds on [OpenPI](https://github.com/Physical-Intelligence/openpi), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), and [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL). The upstream architecture and pretrained models are credited to their respective authors. See the original license and notice files for applicable terms.

## Experiment Records

- [Final evaluation configuration](docs/experiments/final_config.json)
- [Independent perturbation evaluation](docs/experiments/final_report.json)
- [Clean rollout evaluation](docs/experiments/clean_report.json)
- [Frozen code checksums](docs/experiments/code_sha256.txt)

The final online hybrid evaluation uses the V3 agent adapter
(step 300) and the recovery policy checkpoint at step 200.
V4 is a subsequent dataset-balancing and diagnostic experiment.

