import json
import base64
from pathlib import Path
from collections import Counter

from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8003/v1",
    api_key="local",
    timeout=180
)

root = Path("data/judge_vqa_v0")

samples = [
    json.loads(line)
    for line in (root / "dataset.jsonl").read_text().splitlines()
    if line.strip()
]

prompts = {
    "J0": (
        "Answer the visual question. "
        'Return JSON: {"answer": "yes"} or '
        '{"answer": "no"} or {"answer": "unknown"}.'
    ),
    "J1": (
        "You are a robot manipulation state verifier. "
        "Identify the requested object and the basket. "
        "Check whether the object is inside the basket, "
        "not merely close to it or held above it. "
        "Use only visible evidence. "
        "If uncertain, answer unknown. "
        "Return concise JSON with keys evidence and answer. "
        "Evidence must be at most 20 words. "
        "Answer must be yes, no, or unknown."
    )
}

rows = []

out = Path("results/day04/judge_eval")
out.mkdir(parents=True, exist_ok=True)

for version, system in prompts.items():

    for sample in samples:

        content = [{
            "type": "text",
            "text": (
                "Two views of the same robot state: "
                "main camera and wrist camera. "
                + sample["question"]
            )
        }]

        for image_path in sample["images"]:

            encoded = base64.b64encode(
                Path(image_path).read_bytes()
            ).decode()

            content.append({
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64," + encoded
                }
            })

        response = client.chat.completions.create(
            model="Qwen2.5-VL-3B-Instruct",
            temperature=0,
            max_tokens=128,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": content}
            ]
        )

        raw = response.choices[0].message.content

        try:
            data = json.loads(
                raw[raw.index("{"):raw.rindex("}") + 1]
            )
            pred = str(data["answer"]).lower().strip()
            if pred not in ["yes", "no", "unknown"]:
                pred = "invalid"
        except Exception:
            pred = "invalid"

        label = "yes" if sample["label"] else "no"

        record = {
            "version": version,
            "sample_id": sample["id"],
            "split": sample["split"],
            "sample_type": sample["sample_type"],
            "label": label,
            "prediction": pred,
            "correct": pred == label,
            "output_tokens": response.usage.completion_tokens,
            "raw": raw
        }

        rows.append(record)

        print(
            version,
            sample["id"],
            "GT:", label,
            "Pred:", pred,
            flush=True
        )

with (out / "predictions.jsonl").open("w") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")

print("\n========== JUDGE RESULTS ==========")

for version in prompts:
    for split in ["dev", "holdout"]:

        selected = [
            r for r in rows
            if r["version"] == version
            and r["split"] == split
        ]

        if not selected:
            continue

        tp = sum(
            r["label"] == "yes"
            and r["prediction"] == "yes"
            for r in selected
        )
        fp = sum(
            r["label"] == "no"
            and r["prediction"] == "yes"
            for r in selected
        )
        fn = sum(
            r["label"] == "yes"
            and r["prediction"] != "yes"
            for r in selected
        )
        negatives = sum(
            r["label"] == "no" for r in selected
        )

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        print({
            "version": version,
            "split": split,
            "samples": len(selected),
            "accuracy": round(
                sum(r["correct"] for r in selected)
                / len(selected), 3
            ),
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "false_positive_rate": round(fp / negatives, 3),
            "predictions": dict(Counter(
                r["prediction"] for r in selected
            ))
        })
