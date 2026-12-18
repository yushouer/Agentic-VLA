import json
from pathlib import Path
from collections import Counter, defaultdict

from PIL import Image

ROOT = Path("data/demo_states_pilot")
STABLE_STEPS = 5

stats = Counter()
reports = []

for manifest in sorted(ROOT.glob("*/*/samples.jsonl")):

    suite = manifest.parent.parent.name
    task = manifest.parent.name

    print(f"\n========== {suite}/{task} ==========")

    samples = [
        json.loads(line)
        for line in manifest.read_text().splitlines()
        if line.strip()
    ]

    groups = defaultdict(list)

    for sample in samples:
        groups[sample["demo"]].append(sample)

    for demo, rows in sorted(groups.items()):

        timeline_path = (
            manifest.parent / demo / "timeline.json"
        )

        data = json.loads(timeline_path.read_text())
        trajectory = data["trajectory"]
        goals = data["goals"]

        states = [
            row["predicates"]
            for row in trajectory
        ]

        assert states
        assert all(len(x) == len(goals) for x in states)

        initial_ok = not any(states[0])
        final_ok = all(states[-1])

        goal_reports = []

        for i, goal in enumerate(goals):

            values = [bool(x[i]) for x in states]

            first_hit = next(
                (t for t, value in enumerate(values) if value),
                None
            )

            stable_hits = [
                t for t in range(STABLE_STEPS - 1, len(values))
                if all(values[t - STABLE_STEPS + 1:t + 1])
            ]

            regressions = sum(
                values[t - 1] and not values[t]
                for t in range(1, len(values))
            )

            goal_reports.append({
                "goal": goal,
                "first_hit": first_hit,
                "stable_hit": (
                    stable_hits[0] if stable_hits else None
                ),
                "regressions": regressions
            })

        alignment_ok = True
        image_ok = True

        for row in rows:

            t = row["step"]

            if not 0 <= t < len(states):
                alignment_ok = False
                continue

            if row["predicates"] != states[t]:
                alignment_ok = False

            if len(row["images"]) != 2:
                image_ok = False

            for path in row["images"]:

                try:
                    with Image.open(path) as image:
                        image.load()
                        if image.size != (448, 448):
                            image_ok = False
                except Exception:
                    image_ok = False

        stable_ok = all(
            g["stable_hit"] is not None
            for g in goal_reports
        )

        passed = (
            initial_ok
            and final_ok
            and stable_ok
            and alignment_ok
            and image_ok
        )

        record = {
            "suite": suite,
            "task": task,
            "demo": demo,
            "trajectory_length": len(states),
            "samples": len(rows),
            "initial_ok": initial_ok,
            "final_ok": final_ok,
            "stable_ok": stable_ok,
            "alignment_ok": alignment_ok,
            "image_ok": image_ok,
            "goals": goal_reports,
            "passed": passed
        }

        reports.append(record)

        stats["episodes"] += 1
        stats["samples"] += len(rows)
        stats["passed"] += int(passed)

        if passed:
            stats["accepted_samples"] += len(rows)

        print(json.dumps(record, ensure_ascii=False))

out = Path("results/day05/data_quality")
out.mkdir(parents=True, exist_ok=True)

(out / "audit_report.json").write_text(
    json.dumps(reports, indent=2, ensure_ascii=False)
)

print("\n========== QUALITY SUMMARY ==========")

for key, value in stats.items():
    print(f"{key}: {value}")

print("Rejected episodes:", stats["episodes"] - stats["passed"])

if stats["episodes"]:
    print("Pass rate:", stats["passed"] / stats["episodes"])
