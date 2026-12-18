import argparse
import json
import math
import random
import time
from pathlib import Path
from collections import defaultdict

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2_5_VLForConditionalGeneration

from data_collator import (
    MODEL_ROOT,
    load_processor,
    AgentDataCollator,
)


parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=60)
parser.add_argument("--grad-accum", type=int, default=4)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--out", required=True)
args = parser.parse_args()

assert args.steps > 0
assert args.grad_accum > 0

random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1
assert torch.cuda.is_bf16_supported()

device = torch.device("cuda:0")

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

print("GPU:", torch.cuda.get_device_name(0))
print("Model:", MODEL_ROOT)

rows = [
    json.loads(line)
    for line in Path(
        "data/agent_sft_tiny/train.jsonl"
    ).read_text().splitlines()
    if line.strip()
]

assert len(rows) == 12

processor = load_processor()
collator = AgentDataCollator(
    processor,
    max_length=2048
)

# Cache processed CPU tensors for the tiny dataset.
# Avoid repeated image processing every epoch.
batches = [collator([r]) for r in rows]

print("PASS: Dataset processed")

# Load frozen base model.
base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    str(MODEL_ROOT),
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
    local_files_only=True,
).to(device)

base.requires_grad_(False)
base.config.use_cache = False

# Select exact language-model linear layers.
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

assert targets, "No language-model LoRA targets found"

layer_count = len(base.model.layers)

assert len(targets) == 7 * layer_count, (
    len(targets), layer_count
)

(out / "lora_targets.json").write_text(
    json.dumps(targets, indent=2)
)

print("Language layers:", layer_count)
print("LoRA target modules:", len(targets))

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=targets,
)

model = get_peft_model(base, lora_config)

# Non-reentrant checkpointing is suitable for
# training adapters with a frozen base.
model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    }
)

model.config.use_cache = False

trainable = [
    (name, param)
    for name, param in model.named_parameters()
    if param.requires_grad
]

assert trainable

assert all(
    "lora_" in name
    and ".visual." not in name
    for name, _ in trainable
)

trainable_count = sum(
    p.numel() for _, p in trainable
)

total_count = sum(
    p.numel() for p in model.parameters()
)

parameter_report = {
    "target_modules": len(targets),
    "language_layers": layer_count,
    "trainable_params": trainable_count,
    "total_params": total_count,
    "trainable_percent": (
        100 * trainable_count / total_count
    ),
    "trainable_dtypes": sorted({
        str(p.dtype) for _, p in trainable
    }),
    "trainable_names": [
        name for name, _ in trainable
    ]
}

(out / "parameters.json").write_text(
    json.dumps(parameter_report, indent=2)
)

model.print_trainable_parameters()

print(
    "Trainable dtypes:",
    parameter_report["trainable_dtypes"]
)

print("PASS: Only language LoRA parameters trainable")

optimizer = torch.optim.AdamW(
    [p for _, p in trainable],
    lr=args.lr,
    weight_decay=0.0
)


def to_gpu(batch):
    return {
        key: value.to(device)
        for key, value in batch.items()
    }


def parse_json(raw):
    try:
        return json.loads(raw.strip())
    except Exception:
        return None


@torch.no_grad()
def evaluate(tag):

    model.eval()

    predictions = []
    losses = []

    for row, batch in zip(rows, batches):

        inputs = to_gpu(batch)

        # Teacher-forced loss.
        output = model(
            **inputs,
            use_cache=False
        )

        losses.append(float(output.loss.item()))
        del output

        # Build prompt-only generation input.
        # Do not include the ground-truth answer.
        label_positions = (
            batch["labels"][0] != -100
        ).nonzero(as_tuple=True)[0]

        prompt_len = int(label_positions[0])

        gen_inputs = {
            k: v for k, v in inputs.items()
            if k != "labels"
        }

        for key in ["input_ids", "attention_mask"]:
            gen_inputs[key] = (
                gen_inputs[key][:, :prompt_len]
            )

        generated = model.generate(
            **gen_inputs,
            max_new_tokens=160,
            do_sample=False,
            use_cache=True,
            pad_token_id=processor.tokenizer.pad_token_id
        )

        answer_ids = generated[0, prompt_len:]

        raw = processor.tokenizer.decode(
            answer_ids,
            skip_special_tokens=True
        )

        prediction = parse_json(raw)

        target = json.loads(
            row["messages"][-1]["content"]
        )

        predictions.append({
            "id": row["id"],
            "type": row["type"],
            "target": target,
            "prediction": prediction,
            "raw": raw,
            "valid_json": isinstance(prediction, dict),
            "exact_match": prediction == target
        })

        del inputs, gen_inputs, generated

    result = {
        "tag": tag,
        "mean_loss": sum(losses) / len(losses),
        "valid_json": sum(
            r["valid_json"] for r in predictions
        ),
        "exact_match": sum(
            r["exact_match"] for r in predictions
        ),
        "samples": len(predictions),
    }

    for kind in sorted({r["type"] for r in predictions}):

        group = [
            r for r in predictions
            if r["type"] == kind
        ]

        result[kind] = {
            "exact_match": sum(
                r["exact_match"] for r in group
            ),
            "samples": len(group)
        }

    (out / f"{tag}_predictions.json").write_text(
        json.dumps(predictions, indent=2)
    )

    print("EVAL:", json.dumps(result), flush=True)

    return result


# Initial evaluation with zero-initialized LoRA updates.
before = evaluate("before")

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

model.train()

# Frozen visual module remains in eval mode.
base.visual.eval()

indices = list(range(len(rows)))
random.shuffle(indices)

cursor = 0
history = []
start = time.perf_counter()

for step in range(1, args.steps + 1):

    optimizer.zero_grad(set_to_none=True)
    step_loss = 0.0

    for micro in range(args.grad_accum):

        if cursor == len(indices):
            random.shuffle(indices)
            cursor = 0

        idx = indices[cursor]
        cursor += 1

        batch = to_gpu(batches[idx])

        result = model(
            **batch,
            use_cache=False
        )

        loss = result.loss

        assert torch.isfinite(loss).item(), (
            step, micro, loss
        )

        step_loss += float(loss.item())

        (loss / args.grad_accum).backward()

        del batch, result, loss

    grad_norm = torch.nn.utils.clip_grad_norm_(
        [p for _, p in trainable],
        max_norm=1.0
    )

    grad_value = float(grad_norm.item())

    assert math.isfinite(grad_value)

    if step == 1:

        assert grad_value > 0, "Zero LoRA gradient"

        nonzero_grad = sum(
            p.grad is not None
            and bool(torch.count_nonzero(p.grad).item())
            for _, p in trainable
        )

        print("Nonzero LoRA gradient tensors:",
              nonzero_grad)

        print("PASS: Forward and backward")

    optimizer.step()

    record = {
        "step": step,
        "loss": step_loss / args.grad_accum,
        "grad_norm": grad_value,
        "peak_allocated_gib": (
            torch.cuda.max_memory_allocated() / 1024**3
        ),
        "peak_reserved_gib": (
            torch.cuda.max_memory_reserved() / 1024**3
        ),
        "elapsed_sec": (
            time.perf_counter() - start
        )
    }

    history.append(record)

    with (out / "train_log.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")

    if step == 1 or step % 5 == 0:
        print("TRAIN:", json.dumps(record), flush=True)

# Store adapter weights, not another full base model.
adapter_dir = out / "adapter"
model.save_pretrained(str(adapter_dir))

print("Adapter saved:", adapter_dir)

after = evaluate("after")

summary = {
    "steps": args.steps,
    "grad_accum": args.grad_accum,
    "before": before,
    "after": after,
    "first_train_loss": history[0]["loss"],
    "last_train_loss": history[-1]["loss"],
    "peak_train_allocated_gib": max(
        x["peak_allocated_gib"] for x in history
    ),
    "peak_train_reserved_gib": max(
        x["peak_reserved_gib"] for x in history
    ),
    "trainable_params": trainable_count,
    "trainable_percent": (
        100 * trainable_count / total_count
    ),
}

(out / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== TINY OVERFIT SUMMARY ==========")
print(json.dumps(summary, indent=2))

print("PASS: LoRA training loop completed")
