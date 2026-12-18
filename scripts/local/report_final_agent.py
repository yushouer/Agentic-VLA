import ast
import json

from pathlib import Path
from collections import Counter
from statistics import mean
from math import comb


ROOT = Path("results/day31")

variants = ["A", "B0", "B", "C"]

groups = {}
reports = {}


def ratio(a, b):
    return round(a / b, 4) if b else None


def avg(values):
    return mean(values) if values else None


for variant in variants:

    path = ROOT / f"eval_{variant}.log"

    assert path.is_file(), path

    rows = []

    for line in path.read_text().splitlines():

        marker = "EPISODE RESULT: "

        if marker in line:

            raw = line.split(marker, 1)[1]

            rows.append(ast.literal_eval(raw))

    assert len(rows) == 15, (
        variant, len(rows)
    )

    ids = {r["init_state_id"] for r in rows}

    assert ids == set(range(35, 50)), ids

    groups[variant] = {
        r["init_state_id"]: r
        for r in rows
    }

    valid = [
        r for r in rows
        if r["injection_valid"]
    ]

    success = [
        r for r in valid
        if r["recovery_success"]
    ]

    clean = [
        r for r in success
        if r["butter_preserved"] is True
    ]

    switched = [
        r for r in rows
        if r["oracle_controller"]["switches"]
    ]

    detected = [
        r for r in valid
        if any(
            e["event"] == "goal_regression"
            for e in r["oracle_controller"]["events"]
        )
    ]

    discarded = sum(
        s["discarded_actions"]
        for r in rows
        for s in r["oracle_controller"]["switches"]
    )

    report = {

        "episodes": len(rows),

        "valid_perturbations": len(valid),

        "task_success_rate": ratio(
            sum(r["task_success"] for r in rows),
            len(rows)
        ),

        "recovery_success_rate": ratio(
            len(success), len(valid)
        ),

        "clean_recovery_rate": ratio(
            len(clean), len(valid)
        ),

        "butter_preservation_rate": ratio(
            sum(
                r["butter_preserved"] is True
                for r in valid
            ),
            len(valid)
        ),

        "regression_record_rate": ratio(
            len(detected), len(valid)
        ),

        "dispatch_rate": ratio(
            sum(
                bool(r["oracle_controller"]["switches"])
                for r in valid
            ),
            len(valid)
        ),

        "switched_episodes": len(switched),

        "success_after_switch": ratio(
            sum(r["task_success"] for r in switched),
            len(switched)
        ),

        "discarded_actions": discarded,

        "mean_total_steps": avg([
            r["steps"] for r in rows
        ]),

        "mean_success_recovery_steps": avg([
            r["recovery_steps"] for r in success
            if r["recovery_steps"] is not None
        ])
    }

    reports[variant] = report

    print(f"\n========== VARIANT {variant} ==========")

    print(json.dumps(report, indent=2))


print("\n========== PAIRED RESULTS ==========")


paired_reports = {}

for variant in ["B0", "B", "C"]:

    base = groups["A"]
    agent = groups[variant]

    common = [
        eid for eid in sorted(base)
        if base[eid]["injection_valid"]
        and agent[eid]["injection_valid"]
    ]

    repaired = []
    regressed = []

    for eid in common:

        a = base[eid]["recovery_success"]
        b = agent[eid]["recovery_success"]

        if not a and b:
            repaired.append(eid)

        if a and not b:
            regressed.append(eid)

    n = len(repaired) + len(regressed)

    p = (
        min(
            1.0,
            2 * sum(
                comb(n, k)
                for k in range(
                    min(len(repaired), len(regressed)) + 1
                )
            ) / 2**n
        )
        if n else 1.0
    )

    result = {

        "comparison": f"{variant} vs A",

        "common_valid_episodes": len(common),

        "repaired": repaired,

        "regressed": regressed,

        "net_improvement": (
            len(repaired) - len(regressed)
        ),

        "delta": ratio(
            len(repaired) - len(regressed),
            len(common)
        ),

        "mcnemar_p": p
    }

    paired_reports[variant] = result

    print(result)


print("\n========== HYBRID ASYNC METRICS ==========")


totals = Counter()
reasons = Counter()

delays = []
latencies = []

for r in groups["C"].values():

    h = r["hybrid_controller"]

    m = h["monitor"]

    for key in [
        "submitted",
        "executed",
        "completed",
        "replaced",
        "cancelled",
        "errors"
    ]:

        totals[key] += m[key]

    for event in h["diagnosis_events"]:

        reasons[event["guard_reason"]] += 1

        totals["accepted"] += int(
            event["accepted"]
        )

        delays.append(
            event["delay_steps"]
        )

        latencies.append(
            event["inference_sec"]
        )


async_report = {

    **dict(totals),

    "guard_reasons": dict(reasons),

    "replacement_ratio": ratio(
        totals["replaced"],
        totals["submitted"]
    ),

    "mean_inference_sec": avg(latencies),

    "mean_delay_steps": avg(delays),

    "max_delay_steps": (
        max(delays) if delays else None
    )
}

print(json.dumps(async_report, indent=2))


output = {

    "variants": reports,

    "paired": paired_reports,

    "async": async_report
}

(ROOT / "final_report.json").write_text(
    json.dumps(output, indent=2)
)

print("\nPASS: Final Agent evaluation report")
