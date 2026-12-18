import json
import base64
import time
from pathlib import Path
from collections import Counter

from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8003/v1",
    api_key="local",
    timeout=180,
)

SYSTEM = (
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

MODES = {
    "M0_text": [],
    "M1_main": [0],
    "M2_wrist": [1],
    "M3_dual": [0, 1],
}

samples = [
    json.loads(line)
    for line in Path(
        "data/judge_vqa_v0/dataset.jsonl"
    ).read_text().splitlines()
]

samples = [
    s for s in samples if s["split"] == "dev"
]

out = Path("results/day04/view_ablation")
out.mkdir(parents=True, exist_ok=True)

rows = []

with (out / "predictions.jsonl").open("w") as f:

    for mode, indices in MODES.items():

        for sample in samples:

            content = [{
                "type": "text",
                "text": sample["question"]
            }]

            for idx in indices:

                camera = (
                    "Main camera"
                    if idx == 0 else "Wrist camera"
                )

                content.append({
                    "type": "text",
                    "text": camera
                })

                encoded = base64.b64encode(
                    Path(
                        sample["images"][idx]
                    ).read_bytes()
                ).decode()

                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64," + encoded
                    }
                })

            start = time.perf_counter()

            response = client.chat.completions.create(
                model="Qwen2.5-VL-3B-Instruct",
                temperature=0,
                max_tokens=128,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": content}
                ]
            )

            elapsed = time.perf_counter() - start
            raw = response.choices[0].message.content

            try:
                data = json.loads(
                    raw[raw.index("{"):raw.rindex("}") + 1]
                )

                pred = data["answer"].strip().lower()

                if pred not in ["yes", "no", "unknown"]:
                    pred = "invalid"

            except Exception:
                pred = "invalid"

            label = "yes" if sample["label"] else "no"

            row = {
                "mode": mode,
                "sample_id": sample["id"],
                "sample_type": sample["sample_type"],
                "label": label,
                "prediction": pred,
                "latency_sec": elapsed,
                "raw": raw,
            }

            rows.append(row)

            f.write(json.dumps(row) + "\n")
            f.flush()

            print(
                mode,
                sample["id"],
                label,
                "->",
                pred,
                flush=True
            )

print("\n========== VIEW ABLATION ==========")

for mode in MODES:

    selected = [
        r for r in rows if r["mode"] == mode
    ]

    tp = sum(
        r["label"] == "yes" and r["prediction"] == "yes"
        for r in selected
    )
    fp = sum(
        r["label"] == "no" and r["prediction"] == "yes"
        for r in selected
    )
    tn = sum(
        r["label"] == "no" and r["prediction"] == "no"
        for r in selected
    )

    positives = sum(r["label"] == "yes" for r in selected)
    negatives = sum(r["label"] == "no" for r in selected)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / positives

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print({
        "mode": mode,
        "accuracy": round((tp + tn) / len(selected), 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "fpr": round(fp / negatives, 3),
        "unknown_rate": round(
            sum(r["prediction"] == "unknown" for r in selected)
            / len(selected), 3
        ),
        "mean_latency": round(
            sum(r["latency_sec"] for r in selected)
            / len(selected), 3
        ),
        "predictions": dict(Counter(
            r["prediction"] for r in selected
        ))
    })
