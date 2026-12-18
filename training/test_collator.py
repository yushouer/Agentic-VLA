import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np

from data_collator import (
    load_processor,
    AgentDataCollator,
)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--per-type",
    type=int,
    default=4
)

args = parser.parse_args()

processor = load_processor()

collator = AgentDataCollator(
    processor,
    max_length=2048
)

path = Path("data/agent_sft_pilot/train.jsonl")

rows = [
    json.loads(line)
    for line in path.read_text().splitlines()
]

groups = defaultdict(list)

for row in rows:
    groups[row["type"]].append(row)

stats = defaultdict(list)

for kind, samples in groups.items():

    print(f"\n========== {kind} ==========")

    # Cover relatively short and long textual answers.
    samples = sorted(
        samples,
        key=lambda r: len(r["messages"][-1]["content"])
    )

    if args.per_type > 0:
        indices = np.linspace(
            0,
            len(samples) - 1,
            min(args.per_type, len(samples)),
            dtype=int
        )

        samples = [samples[i] for i in indices]

    for sample in samples:

        batch = collator([sample])

        ids = batch["input_ids"]
        labels = batch["labels"]

        supervised = labels[0][labels[0] != -100]

        image_token_id = (
            processor.tokenizer.convert_tokens_to_ids(
                "<|image_pad|>"
            )
        )

        visual_tokens = int(
            (ids == image_token_id).sum()
        )

        grid = batch["image_grid_thw"]

        merge_size = processor.image_processor.merge_size

        expected_visual_tokens = int(
            grid.prod(dim=1).sum().item()
            // (merge_size ** 2)
        )

        assert visual_tokens == expected_visual_tokens

        stats[kind].append({
            "length": ids.shape[1],
            "visual_tokens": visual_tokens,
            "supervised_tokens": supervised.numel()
        })

        print("ID:", sample["id"])
        print("Input IDs:", tuple(ids.shape))
        print("Pixel Values:", tuple(
            batch["pixel_values"].shape
        ))
        print("Image Grid:", grid.tolist())
        print("Total tokens:", ids.shape[1])
        print("Visual tokens:", visual_tokens)
        print("Assistant tokens:", supervised.numel())

        print("Decoded supervised answer:")

        print(processor.tokenizer.decode(
            supervised.tolist(),
            skip_special_tokens=True
        ))

        print("PASS: Loss mask and visual alignment")

print("\n========== TOKEN SUMMARY ==========")

for kind, records in stats.items():

    lengths = [r["length"] for r in records]

    print({
        "type": kind,
        "samples": len(records),
        "min_tokens": min(lengths),
        "max_tokens": max(lengths),
        "mean_tokens": round(float(np.mean(lengths)), 1),
        "mean_visual_tokens": round(float(np.mean([
            r["visual_tokens"] for r in records
        ])), 1),
        "mean_assistant_tokens": round(float(np.mean([
            r["supervised_tokens"] for r in records
        ])), 1),
    })

print("\nPASS: Multimodal collator smoke test")
