import json
from pathlib import Path
from collections import defaultdict
from statistics import mean


def ratio(a, b):
    return round(a / b, 4) if b else None


def strict_equal(a, b):

    if type(a) != type(b):
        return False

    if isinstance(b, list):

        return (
            all(isinstance(x, str) for x in a)
            and sorted(a) == sorted(b)
        )

    return a == b


def prediction(r):
    return r["prediction"] or {}


def equal_field(r, key):

    return strict_equal(
        prediction(r).get(key),
        r["target"][key]
    )


def semantic(r):

    fields = {
        "spatial_vqa": [
            "object", "relation", "target", "satisfied"
        ],
        "temporal_judge": [
            "previous_satisfied",
            "current_satisfied",
            "change"
        ],
        "memory_cot": [
            "newly_satisfied",
            "regressed",
            "completed_goals",
            "remaining_goals",
            "decision"
        ],
        "failure_diagnosis": [
            "failure_type",
            "regressed_goals",
            "decision"
        ]
    }[r["type"]]

    return all(equal_field(r, k) for k in fields)


def spatial_label(r):

    p = prediction(r)

    if not all(equal_field(r, k) for k in [
        "object", "relation", "target"
    ]):
        return None

    x = p.get("satisfied")

    return x if type(x) is bool else None


def failure_label(r):

    p = prediction(r)

    goals = p.get("regressed_goals")

    if not isinstance(goals, list):
        return None

    if not all(isinstance(x, str) for x in goals):
        return None

    label = bool(goals)

    expected_type = (
        "goal_regression"
        if label else "no_observed_regression"
    )

    if p.get("failure_type") != expected_type:
        return None

    return label


def binary(rows, gt_fn, pred_fn):

    pairs = [
        (gt_fn(r), pred_fn(r))
        for r in rows
    ]

    tp = sum(a is True and b is True for a, b in pairs)
    tn = sum(a is False and b is False for a, b in pairs)
    fp = sum(a is False and b is True for a, b in pairs)
    fn = sum(a is True and b is False for a, b in pairs)

    invalid_pos = sum(
        a is True and b is None for a, b in pairs
    )

    invalid_neg = sum(
        a is False and b is None for a, b in pairs
    )

    pos = tp + fn + invalid_pos
    neg = tn + fp + invalid_neg

    f1_pos = ratio(
        2 * tp,
        2 * tp + fp + fn + invalid_pos
    )

    f1_neg = ratio(
        2 * tn,
        2 * tn + fp + fn + invalid_neg
    )

    return {
        "n": len(rows),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "invalid": invalid_pos + invalid_neg,
        "accuracy": ratio(tp + tn, len(rows)),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, pos),
        "negative_recall": ratio(tn, neg),
        "fpr": ratio(fp, neg),
        "f1": f1_pos,
        "macro_f1": (
            round((f1_pos + f1_neg) / 2, 4)
            if f1_pos is not None and f1_neg is not None
            else None
        )
    }


def report(rows):

    for kind in [
        "spatial_vqa",
        "temporal_judge",
        "memory_cot",
        "failure_diagnosis"
    ]:

        group = [
            r for r in rows
            if r["type"] == kind
        ]

        if not group:
            continue

        n = len(group)

        print("\nTYPE:", kind, "N:", n)

        print("JSON rate:", ratio(
            sum(r["valid_json"] for r in group), n
        ))

        print("Semantic accuracy:", ratio(
            sum(semantic(r) for r in group), n
        ))

        if kind == "spatial_vqa":

            print("Spatial:", binary(
                group,
                lambda r: r["target"]["satisfied"],
                spatial_label
            ))

            objects = defaultdict(list)

            for r in group:

                a = r["target"]

                objects[
                    (a["object"], a["relation"], a["target"])
                ].append(r)

            for key, values in sorted(objects.items()):

                print(
                    key,
                    binary(
                        values,
                        lambda r: r["target"]["satisfied"],
                        spatial_label
                    )
                )

            pairs = defaultdict(list)

            for r in group:

                g = r["metadata"].get("contrastive_group")

                if g is not None:

                    pairs[
                        (r["episode_id"], g)
                    ].append(r)

            valid_pairs = [
                pair for pair in pairs.values()
                if len(pair) == 2
                and pair[0]["target"]["satisfied"]
                    != pair[1]["target"]["satisfied"]
            ]

            good = sum(
                all(semantic(r) for r in pair)
                for pair in valid_pairs
            )

            print(
                "Contrastive pair accuracy:",
                good, "/", len(valid_pairs)
            )

        elif kind == "temporal_judge":

            classes = [
                "unchanged_satisfied",
                "unchanged_unsatisfied",
                "became_satisfied",
                "became_unsatisfied"
            ]

            recalls = []

            for change in classes:

                values = [
                    r for r in group
                    if r["target"]["change"] == change
                ]

                recall = ratio(
                    sum(semantic(r) for r in values),
                    len(values)
                )

                if recall is not None:
                    recalls.append(recall)

                print(
                    change,
                    "N:", len(values),
                    "joint recall:", recall
                )

            print(
                "Mean class recall:",
                mean(recalls) if recalls else None
            )

        elif kind == "memory_cot":

            for key in [
                "newly_satisfied",
                "regressed",
                "completed_goals",
                "remaining_goals",
                "decision"
            ]:

                print(key, ratio(
                    sum(equal_field(r, key) for r in group),
                    n
                ))

            positive = [
                r for r in group
                if r["target"]["regressed"]
            ]

            print("Positive regression goal recall:", ratio(
                sum(equal_field(r, "regressed") for r in positive),
                len(positive)
            ))

        else:

            print("Failure detection:", binary(
                group,
                lambda r: bool(r["target"]["regressed_goals"]),
                failure_label
            ))

            positive = [
                r for r in group
                if r["target"]["regressed_goals"]
            ]

            print("Positive failure goal accuracy:", ratio(
                sum(
                    equal_field(r, "regressed_goals")
                    for r in positive
                ),
                len(positive)
            ))


root = Path("results/day20/evaluations")

for path in sorted(root.glob("*_full.jsonl")):

    if path.stem.startswith("failure_cf_"):
        continue

    rows = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

    expected = Path(
        "results/day20/eval_panel.jsonl"
    ).read_text().splitlines()

    expected_ids = {
        json.loads(line)["id"]
        for line in expected if line.strip()
    }

    assert len(rows) == len(expected_ids)
    assert {r["id"] for r in rows} == expected_ids

    print("\n==============================")
    print("MODEL:", path.stem)
    print("==============================")

    print(
        "Mean latency:",
        mean(r["latency_sec"] for r in rows)
    )

    for source in [
        "demonstration",
        "controlled_perturbation"
    ]:

        subset = [
            r for r in rows
            if r["source"] == source
        ]

        print("\nSOURCE:", source)
        report(subset)
