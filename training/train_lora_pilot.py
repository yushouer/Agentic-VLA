import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2_5_VLForConditionalGeneration

from data_collator import (
    MODEL_ROOT,
    load_processor,
    AgentDataCollator,
)

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--grad-accum", type=int, default=8)
parser.add_argument("--lr", type=float, default=5e-5)
parser.add_argument("--out", required=True)
args = parser.parse_args()

assert args.epochs > 0
assert args.grad_accum > 0

random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

assert torch.cuda.device_count() == 1
assert torch.cuda.is_bf16_supported()

device = torch.device("cuda:0")
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

assert not (out / "train_log.jsonl").exists(), \
    "Use a new output directory"

rows = [
    json.loads(line)
    for line in Path(
        "data/agent_sft_pilot/train.jsonl"
    ).read_text().splitlines()
    if line.strip()
]

assert len(rows) == 227
assert all(r["split"] == "train" for r in rows)

processor = load_processor()
collator = AgentDataCollator(processor, max_length=2048)

base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    str(MODEL_ROOT),
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
    local_files_only=True
).to(device)

base.requires_grad_(False)
base.config.use_cache = False

suffixes = {
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
}

targets = [
    name
    for name, module in base.named_modules()
    if isinstance(module, torch.nn.Linear)
    and name.startswith("model.layers.")
    and name.split(".")[-1] in suffixes
]

assert len(targets) == 252

model = get_peft_model(
    base,
    LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets
    )
)

model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    }
)

model.config.use_cache = False

trainable = [
    p for name, p in model.named_parameters()
    if p.requires_grad
]

assert sum(p.numel() for p in trainable) == 29933568

model.print_trainable_parameters()

optimizer = torch.optim.AdamW(
    trainable,
    lr=args.lr,
    weight_decay=0.0
)

# Cache the preprocessed samples on CPU.
# Never cache the full dataset on GPU.
batches = []

for i, row in enumerate(rows, 1):

    batches.append(collator([row]))

    if i % 50 == 0:
        print("Processed:", i, "/", len(rows), flush=True)

print("PASS: Train dataset processed")

cpu_bytes = sum(
    tensor.numel() * tensor.element_size()
    for batch in batches
    for tensor in batch.values()
)

print("Cached CPU tensors GiB:", cpu_bytes / 1024**3)

global_step = 0
start = time.perf_counter()

torch.cuda.reset_peak_memory_stats()

epoch_reports = []

for epoch in range(1, args.epochs + 1):

    model.train()
    base.visual.eval()

    indices = list(range(len(rows)))
    random.shuffle(indices)

    losses = []

    for offset in range(0, len(indices), args.grad_accum):

        group = indices[offset:offset + args.grad_accum]

        optimizer.zero_grad(set_to_none=True)

        micro_losses = []

        for idx in group:

            batch = {
                k: v.to(device)
                for k, v in batches[idx].items()
            }

            result = model(
                **batch,
                use_cache=False
            )

            loss = result.loss

            assert torch.isfinite(loss).item()

            micro_losses.append(float(loss.item()))

            # Normalize by actual group size.
            # Handles the last incomplete accumulation group.
            (loss / len(group)).backward()

            del batch, result, loss

        grad_norm = torch.nn.utils.clip_grad_norm_(
            trainable,
            max_norm=1.0,
            error_if_nonfinite=True
        )

        optimizer.step()

        global_step += 1
        losses.extend(micro_losses)

        record = {
            "epoch": epoch,
            "global_step": global_step,
            "microbatches": len(group),
            "loss": sum(micro_losses) / len(group),
            "grad_norm": float(grad_norm.item()),
            "peak_allocated_gib": (
                torch.cuda.max_memory_allocated() / 1024**3
            ),
            "peak_reserved_gib": (
                torch.cuda.max_memory_reserved() / 1024**3
            ),
            "elapsed_sec": time.perf_counter() - start
        }

        with (out / "train_log.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")

        if global_step == 1 or global_step % 5 == 0:
            print("TRAIN:", json.dumps(record), flush=True)

    assert len(losses) == len(rows)

    checkpoint = out / f"epoch_{epoch:02d}"

    model.save_pretrained(str(checkpoint))

    report = {
        "epoch": epoch,
        "mean_train_loss": sum(losses) / len(losses),
        "global_step": global_step,
        "checkpoint": str(checkpoint)
    }

    epoch_reports.append(report)

    print("EPOCH:", json.dumps(report), flush=True)

(out / "summary.json").write_text(
    json.dumps({
        "train_samples": len(rows),
        "epochs": epoch_reports,
        "total_optimizer_steps": global_step,
        "peak_allocated_gib": (
            torch.cuda.max_memory_allocated() / 1024**3
        ),
        "peak_reserved_gib": (
            torch.cuda.max_memory_reserved() / 1024**3
        ),
        "elapsed_sec": time.perf_counter() - start
    }, indent=2)
)

print("PASS: Pilot SFT completed")
