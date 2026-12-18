import copy
import json
from pathlib import Path
from collections import Counter

source = Path("results/day20/eval_panel.jsonl")
out = Path("results/day21/failure_counterfactual.jsonl")

rows = [
    json.loads(line)
    for line in source.read_text().splitlines()
    if line.strip()
]

positives = [
    r for r in rows
    if r["type"] == "failure_diagnosis"
    and r["source"] == "controlled_perturbation"
    and json.loads(
        r["messages"][-1]["content"]
    )["regressed_goals"]
]

assert len(positives) == 10

result = []

for row in positives:

    original_target = json.loads(
        row["messages"][-1]["content"]
    )

    assert original_target["regressed_goals"] == [
        "cream cheese box in basket"
    ]

    original_images = [
        item["image"]
        for item in row["messages"][1]["content"]
        if item["type"] == "image"
    ]

    assert len(original_images) == 4

    before = original_images[:2]
    after = original_images[2:]

    cases = {
        "original": before + after,
        "reverse": after + before,
        "static_before": before + before,
        "static_after": after + after
    }

    for mode, paths in cases.items():

        r = copy.deepcopy(row)

        r["id"] = row["id"] + "|" + mode
        r["metadata"]["cf_mode"] = mode
        r["metadata"]["original_id"] = row["id"]

        image_parts = [
            item
            for item in r["messages"][1]["content"]
            if item["type"] == "image"
        ]

        assert len(image_parts) == 4

        for part, path in zip(image_parts, paths):

            assert Path(path).is_file()
            part["image"] = path

        positive = mode == "original"

        answer = (
            original_target
            if positive else
            {
                "failure_type": "no_observed_regression",
                "regressed_goals": [],
                "reasoning": (
                    "No satisfied-to-unsatisfied relation "
                    "is observed between the two observations."
                ),
                "decision": "continue_monitoring"
            }
        )

        r["metadata"]["regression"] = positive

        r["messages"][-1]["content"] = json.dumps(answer)

        result.append(r)

assert len(result) == 40
assert len({r["id"] for r in result}) == 40

with out.open("w") as f:
    for r in result:
        f.write(json.dumps(r) + "\n")

print("Original positive pairs:", len(positives))
print("Counterfactual samples:", len(result))

print("Modes:", dict(Counter(
    r["metadata"]["cf_mode"] for r in result
)))

print("PASS: Temporal counterfactual panel")
