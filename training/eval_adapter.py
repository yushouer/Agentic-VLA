import argparse
import json
import time
from pathlib import Path
from collections import defaultdict

import torch
from peft import PeftModel
from transformers import Qwen2_5_VLForConditionalGeneration

from data_collator import (
    MODEL_ROOT,
    load_processor,
    AgentDataCollator
)

parser = argparse.ArgumentParser()
parser.add_argument("--adapter", default=None)
parser.add_argument("--tag", required=True)
parser.add_argument("--data", default="data/agent_sft_pilot/dev.jsonl")
args = parser.parse_args()

device = torch.device("cuda:0")

out = Path("results/day09/pilot_eval")
out.mkdir(parents=True, exist_ok=True)

rows = [
    json.loads(line)
    for line in Path(args.data).read_text().splitlines()
    if line.strip()
]

assert all(r["split"] == "dev" for r in rows)

processor = load_processor()
collator = AgentDataCollator(processor, max_length=2048)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    str(MODEL_ROOT),
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
    local_files_only=True
).to(device)

if args.adapter:
    model = PeftModel.from_pretrained(
        model,
        args.adapter,
        is_trainable=False
    )
    print("Adapter loaded:", args.adapter)

model.eval()

def same(expected, actual):

    if isinstance(expected, bool):
        return type(actual) is bool and expected == actual

    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and all(isinstance(x, str) for x in actual)
            and sorted(expected) == sorted(actual)
        )

    return expected == actual


predictions = []

with torch.inference_mode():

    for i, row in enumerate(rows, 1):

        batch = collator([row])

        positions = (
            batch["labels"][0] != -100
        ).nonzero(as_tuple=True)[0]

        prompt_len = int(positions[0])

        inputs = {
            k: v.to(device)
            for k, v in batch.items()
            if k != "labels"
        }

        for key in ["input_ids", "attention_mask"]:
            inputs[key] = inputs[key][:, :prompt_len]

        torch.cuda.synchronize()
        start = time.perf_counter()

        generated = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            use_cache=True,
            pad_token_id=processor.tokenizer.pad_token_id
        )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        raw = processor.tokenizer.decode(
            generated[0, prompt_len:],
            skip_special_tokens=True
        )

        try:
            pred = json.loads(raw.strip())
            if not isinstance(pred, dict):
                pred = None
        except Exception:
            pred = None

        target = json.loads(
            row["messages"][-1]["content"]
        )

        fields = {
            key: same(
                expected,
                pred.get(key) if pred else None
            )
            for key, expected in target.items()
        }

        semantic_fields = [
            key for key in fields
            if key != "reasoning"
        ]

        record = {
            "id": row["id"],
            "type": row["type"],
            "metadata": row["metadata"],
            "target": target,
            "prediction": pred,
            "raw": raw,
            "valid_json": pred is not None,
            "exact_match": pred == target,
            "semantic_match": all(
                fields[key] for key in semantic_fields
            ),
            "fields": fields,
            "latency_sec": elapsed
        }

        predictions.append(record)

        print(
            i, "/", len(rows),
            row["type"],
            "Semantic:", record["semantic_match"],
            flush=True
        )

        del batch, inputs, generated

groups = defaultdict(list)

for row in predictions:
    groups[row["type"]].append(row)

metrics = {}

for kind, selected in groups.items():

    n = len(selected)

    result = {
        "samples": n,
        "json_valid_rate": sum(
            r["valid_json"] for r in selected
        ) / n,
        "exact_match": sum(
            r["exact_match"] for r in selected
        ) / n,
        "semantic_match": sum(
            r["semantic_match"] for r in selected
        ) / n,
        "mean_latency": sum(
            r["latency_sec"] for r in selected
        ) / n
    }

    result["field_accuracy"] = {
        key: sum(
            r["fields"][key] for r in selected
        ) / n
        for key in selected[0]["fields"]
    }

    if kind == "spatial_vqa":

        tp = fp = tn = fn = invalid = 0

        for r in selected:

            gt = r["target"]["satisfied"]

            pred = (
                r["prediction"].get("satisfied")
                if r["prediction"] else None
            )

            if type(pred) is not bool:
                invalid += 1
                if gt:
                    fn += 1
            elif gt and pred:
                tp += 1
            elif not gt and pred:
                fp += 1
            elif not gt and not pred:
                tn += 1
            else:
                fn += 1

        positive = sum(
            r["target"]["satisfied"] for r in selected
        )
        negative = n - positive

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / positive if positive else 0

        result.update({
            "accuracy": (tp + tn) / n,
            "precision": precision,
            "recall": recall,
            "f1": (
                2 * precision * recall / (precision + recall)
                if precision + recall else 0
            ),
            "fpr": fp / negative if negative else None,
            "specificity": tn / negative if negative else None,
            "invalid_rate": invalid / n,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "positive_samples": positive,
            "negative_samples": negative
        })

        # Test whether the model can distinguish
        # different target objects in the same image.
        pairs = defaultdict(list)

        for r in selected:
            group = r["metadata"].get("contrastive_group")
            if group:
                pairs[group].append(r)

        complete_pairs = [
            pair for pair in pairs.values()
            if len(pair) == 2
        ]

        result["contrastive_pairs"] = len(complete_pairs)
        result["contrastive_pair_accuracy"] = (
            sum(
                all(r["fields"]["satisfied"] for r in pair)
                for pair in complete_pairs
            ) / len(complete_pairs)
            if complete_pairs else None
        )

        # Check performance by object and true label.
        by_object_label = defaultdict(list)

        for r in selected:
            key = (
                r["target"]["object"]
                + "|"
                + str(r["target"]["satisfied"])
            )
            by_object_label[key].append(r)

        result["object_label_accuracy"] = {
            key: {
                "correct": sum(
                    r["fields"]["satisfied"] for r in items
                ),
                "samples": len(items)
            }
            for key, items in by_object_label.items()
        }

    if kind == "temporal_judge":

        by_change = defaultdict(list)

        for r in selected:
            by_change[r["target"]["change"]].append(r)

        result["transition_accuracy"] = {
            change: {
                "correct": sum(
                    r["fields"]["change"] for r in items
                ),
                "samples": len(items)
            }
            for change, items in by_change.items()
        }

    metrics[kind] = result

(out / f"{args.tag}_predictions.json").write_text(
    json.dumps(predictions, indent=2)
)

(out / f"{args.tag}_metrics.json").write_text(
    json.dumps(metrics, indent=2)
)

print("\n========== EVALUATION RESULTS ==========")
print(json.dumps(metrics, indent=2))

print("PASS: Independent adapter evaluation")
