import argparse
import copy
import json
import random
import time
from pathlib import Path
from collections import defaultdict

import torch
from PIL import Image

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration
)

from peft import PeftModel
from data_collator import AgentDataCollator


parser = argparse.ArgumentParser()

parser.add_argument("--adapter", default=None)
parser.add_argument("--tag", required=True)

parser.add_argument(
    "--mode",
    choices=["full", "text", "swap"],
    default="full"
)

args = parser.parse_args()

rng = random.Random(42)

MODEL = (
    Path.home()
    / ".cache/huggingface/hub"
    / "models--Qwen--Qwen2.5-VL-3B-Instruct"
    / "snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3"
)

rows = [
    json.loads(line)
    for line in Path(
        "results/day28/gpu_smoke_panel.jsonl"
    ).read_text().splitlines()
    if line.strip()
]

assert all(r["split"] == "dev" for r in rows)

OUT = Path("results/day28/gpu_smoke_evaluations")
OUT.mkdir(parents=True, exist_ok=True)

output = OUT / f"{args.tag}_{args.mode}.jsonl"
assert not output.exists(), output


def target(row):
    return json.loads(row["messages"][-1]["content"])


def relation_key(row):

    a = target(row)

    return (
        row["source"],
        a["object"],
        a["relation"],
        a["target"]
    )


spatial = [
    r for r in rows
    if r["type"] == "spatial_vqa"
]

donor_groups = defaultdict(list)

for r in spatial:

    donor_groups[
        relation_key(r)
        + (target(r)["satisfied"],)
    ].append(r)

if args.mode != "full":
    rows = spatial

processor = AutoProcessor.from_pretrained(
    str(MODEL),
    local_files_only=True,
    use_fast=False,
    min_pixels=256 * 28 * 28,
    max_pixels=512 * 28 * 28
)


def prepare(messages):

    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    images = []

    for message in messages:

        content = message["content"]

        if not isinstance(content, list):
            continue

        for item in content:

            if item["type"] == "image":

                with Image.open(item["image"]) as im:
                    images.append(im.convert("RGB"))

    return processor(
        text=[prompt],
        images=images or None,
        padding=True,
        return_tensors="pt"
    )


# Verify the inference prompt is identical to
# the prompt prefix used during SFT.

collator = AgentDataCollator(
    processor,
    max_length=2048
)

if args.mode == "full":

    for kind in sorted({r["type"] for r in rows}):

        row = next(
            r for r in rows
            if r["type"] == kind
        )

        train_batch = collator([row])

        start = int(
            torch.nonzero(
                train_batch["labels"][0] != -100
            )[0].item()
        )

        infer_batch = prepare(
            row["messages"][:-1]
        )

        assert torch.equal(
            infer_batch["input_ids"][0],
            train_batch["input_ids"][0, :start]
        ), kind

        assert torch.equal(
            infer_batch["image_grid_thw"],
            train_batch["image_grid_thw"]
        ), kind

        print("PROMPT ALIGNMENT PASS:", kind)


base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    str(MODEL),
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
    local_files_only=True
).to("cuda")

model = (
    PeftModel.from_pretrained(
        base, args.adapter
    )
    if args.adapter
    else base
)

model.eval()
model.config.use_cache = True

processed = 0
skipped = 0

with output.open("w") as f:

    for row in rows:

        messages = copy.deepcopy(
            row["messages"][:-1]
        )

        original = target(row)
        expected = original
        donor_id = None

        if args.mode == "text":

            for m in messages:

                if isinstance(m["content"], list):

                    m["content"] = [
                        item for item in m["content"]
                        if item["type"] != "image"
                    ]

        elif args.mode == "swap":

            donors = donor_groups.get(
                relation_key(row)
                + (not original["satisfied"],),
                []
            )

            if not donors:
                skipped += 1
                continue

            donor = rng.choice(donors)
            donor_id = donor["id"]

            donor_images = [
                item["image"]
                for item in donor["messages"][1]["content"]
                if item["type"] == "image"
            ]

            image_parts = [
                item
                for item in messages[1]["content"]
                if item["type"] == "image"
            ]

            assert len(image_parts) == len(donor_images) == 2

            for part, path in zip(
                image_parts, donor_images
            ):
                part["image"] = path

            expected = target(donor)

        inputs = prepare(messages)

        inputs = {
            k: v.to("cuda")
            for k, v in inputs.items()
        }

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.inference_mode():

            output_ids = model.generate(
                **inputs,
                max_new_tokens=160,
                do_sample=False,
                use_cache=True
            )

        torch.cuda.synchronize()

        latency = time.perf_counter() - t0

        new_ids = output_ids[
            0, inputs["input_ids"].shape[1]:
        ]

        raw = processor.tokenizer.decode(
            new_ids,
            skip_special_tokens=True
        ).strip()

        try:

            prediction = json.loads(raw)

            if not isinstance(prediction, dict):
                prediction = None

        except (ValueError, TypeError):
            prediction = None

        record = {
            "id": row["id"],
            "episode_id": row["episode_id"],
            "source": row["source"],
            "type": row["type"],
            "metadata": row["metadata"],
            "original_target": original,
            "target": expected,
            "prediction": prediction,
            "valid_json": prediction is not None,
            "donor_id": donor_id,
            "raw": raw,
            "latency_sec": latency,
            "output_tokens": len(new_ids)
        }

        f.write(json.dumps(record) + "\n")
        f.flush()

        processed += 1

        if processed % 25 == 0:

            print(
                args.tag,
                args.mode,
                processed,
                "processed",
                flush=True
            )

        del inputs, output_ids, new_ids

print("========== EVALUATION COMPLETE ==========")
print("Model:", args.tag)
print("Mode:", args.mode)
print("Processed:", processed)
print("Skipped:", skipped)
print("Predictions:", output)
