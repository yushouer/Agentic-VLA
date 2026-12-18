import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration
)

from peft import LoraConfig, get_peft_model

from data_collator import AgentDataCollator


parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--out", required=True)
args = parser.parse_args()

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

OUT = Path(args.out)
assert not OUT.exists(), OUT
OUT.mkdir(parents=True)

MODEL = (
    Path.home()
    / ".cache/huggingface/hub"
    / "models--Qwen--Qwen2.5-VL-3B-Instruct"
    / "snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3"
)

assert MODEL.is_dir()

plan = json.loads(
    Path("results/day22/balanced_plan_v4.json")
    .read_text()
)

rows = [
    json.loads(line)
    for line in Path(plan["dataset"]).read_text().splitlines()
    if line.strip()
]

lookup = {r["id"]: r for r in rows}

assert all(r["split"] == "train" for r in rows)
assert 0 < args.steps <= len(plan["batches"])

processor = AutoProcessor.from_pretrained(
    str(MODEL),
    local_files_only=True,
    use_fast=False,
    min_pixels=256 * 28 * 28,
    max_pixels=512 * 28 * 28
)

collator = AgentDataCollator(
    processor,
    max_length=2048
)

# Check all four task formats before GPU training.

for kind in [
    "spatial_vqa",
    "temporal_judge",
    "memory_cot",
    "failure_diagnosis"
]:

    row = next(r for r in rows if r["type"] == kind)
    batch = collator([row])

    assert batch["input_ids"].shape[-1] <= 2048
    assert (batch["labels"] != -100).any()

    print(
        "COLLATOR PASS:",
        kind,
        "tokens:",
        batch["input_ids"].shape[-1],
        flush=True
    )

base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    str(MODEL),
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
    local_files_only=True
).to("cuda")

for p in base.parameters():
    p.requires_grad_(False)

suffixes = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
)

targets = [
    name
    for name, module in base.named_modules()
    if name.startswith("model.layers.")
    and isinstance(module, torch.nn.Linear)
    and name.rsplit(".", 1)[-1] in suffixes
]

assert len(targets) == 252, len(targets)

model = get_peft_model(
    base,
    LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM"
    )
)

model.config.use_cache = False

model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    }
)

model.train()
base.visual.eval()

trainable = [
    p for p in model.parameters()
    if p.requires_grad
]

for name, p in model.named_parameters():

    if p.requires_grad:
        assert "lora_" in name
        assert p.dtype == torch.float32

total = sum(p.numel() for p in model.parameters())
n_train = sum(p.numel() for p in trainable)

print("\n========== AGENT PARAMETER AUDIT ==========")
print("LoRA targets:", len(targets))
print("Total params:", total)
print("Trainable params:", n_train)
print("Trainable percent:", 100 * n_train / total)

assert n_train == 29933568

optimizer = torch.optim.AdamW(
    trainable,
    lr=5e-5,
    weight_decay=0.0
)

scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lr_lambda=lambda step: min(1.0, (step + 1) / 15)
)

log = OUT / "train_log.jsonl"

torch.cuda.reset_peak_memory_stats()

start = time.perf_counter()

for step, ids in enumerate(
    plan["batches"][:args.steps],
    start=1
):

    optimizer.zero_grad(set_to_none=True)

    losses = []
    task_losses = []

    for uid in ids:

        row = lookup[uid]

        batch = collator([row])

        batch = {
            k: v.to("cuda")
            for k, v in batch.items()
            if isinstance(v, torch.Tensor)
        }

        loss = model(**batch).loss

        assert torch.isfinite(loss).item()

        (loss / len(ids)).backward()

        value = float(loss.detach().item())

        losses.append(value)

        task_losses.append({
            "id": uid,
            "type": row["type"],
            "loss": value
        })

        del batch, loss

    grad_norm = torch.nn.utils.clip_grad_norm_(
        trainable,
        max_norm=1.0,
        error_if_nonfinite=True
    )

    optimizer.step()
    scheduler.step()

    record = {
        "step": step,
        "loss": float(np.mean(losses)),
        "grad_norm": float(grad_norm),
        "lr": optimizer.param_groups[0]["lr"],
        "microbatch_losses": task_losses,
        "peak_allocated_gib": (
            torch.cuda.max_memory_allocated() / 2**30
        ),
        "peak_reserved_gib": (
            torch.cuda.max_memory_reserved() / 2**30
        ),
        "elapsed_sec": time.perf_counter() - start
    }

    with log.open("a") as f:
        f.write(json.dumps(record) + "\n")

    if step == 1 or step % 10 == 0:

        print(
            f"Step {step}/{args.steps}",
            f"loss={record['loss']:.6f}",
            f"grad={record['grad_norm']:.4f}",
            f"allocated={record['peak_allocated_gib']:.2f}GiB",
            f"reserved={record['peak_reserved_gib']:.2f}GiB",
            flush=True
        )

    if step in [150, 300] or step == args.steps:

        dst = OUT / f"step_{step:04d}"

        model.save_pretrained(
            str(dst),
            safe_serialization=True
        )

        print("CHECKPOINT SAVED:", dst, flush=True)


summary = {
    "optimizer_steps": args.steps,
    "microbatches": args.steps * 8,
    "trainable_params": n_train,
    "sampling_plan": "results/day22/balanced_plan_v4.json",
    "elapsed_sec": time.perf_counter() - start,
    "peak_allocated_gib": (
        torch.cuda.max_memory_allocated() / 2**30
    ),
    "peak_reserved_gib": (
        torch.cuda.max_memory_reserved() / 2**30
    )
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== AGENT TRAINING SUMMARY ==========")
print(json.dumps(summary, indent=2))
print("PASS: Agent V3 SFT")
