import json
from pathlib import Path

from collections import Counter

sources = {
    "diagnostic": Path("results/day13/full_retry"),
    "dev": Path("results/day17/dev_snapshots")
}

intervals = [5, 10, 15, 20, 40]

report = []

for source, root in sources.items():

    paths = sorted(root.glob(
        "episode_*/trajectory.json"
    ))

    assert paths, root

    stats = {
        interval: Counter()
        for interval in intervals
    }

    for path in paths:

        data = json.loads(path.read_text())

        eid = data["summary"]["init_state_id"]

        regular = sorted(
            [
                f for f in data["frames"]
                if f["tag"] == "regular"
            ],
            key=lambda f: f["step"]
        )

        before = [
            f for f in data["frames"]
            if f["tag"] == "before_perturbation"
        ]

        after = [
            f for f in data["frames"]
            if f["tag"] == "after_perturbation"
        ]

        injected = (
            bool(data["summary"].get(
                "injection_valid", False
            ))
            and bool(before)
            and bool(after)
        )

        if not injected:
            continue

        assert before[0]["predicates"][0]
        assert not after[0]["predicates"][0]

        result = {
            "source": source,
            "init_state_id": eid,
            "regular_frames": len(regular),
            "before_step": before[0]["step"],
            "after_step": after[0]["step"],
            "intervals": {}
        }

        for interval in intervals:

            selected = []

            for f in regular:

                if (
                    not selected
                    or f["step"] - selected[-1]["step"]
                        >= interval
                ):
                    selected.append(f)

            events = []

            for a, b in zip(
                selected[:-1], selected[1:]
            ):

                if (
                    a["predicates"][0]
                    and not b["predicates"][0]
                ):
                    events.append([
                        a["step"], b["step"]
                    ])

            s = stats[interval]

            s["episodes"] += 1
            s["pairs"] += max(0, len(selected)-1)
            s["covered_episodes"] += int(bool(events))
            s["positive_pairs"] += len(events)

            result["intervals"][interval] = {
                "frames": len(selected),
                "regression_pairs": events
            }

        report.append(result)

    print("\nSOURCE:", source)

    for interval, s in stats.items():

        print({
            "interval": interval,
            **dict(s),
            "coverage": (
                s["covered_episodes"] / s["episodes"]
                if s["episodes"] else None
            )
        })

Path("results/day24/coverage_audit.json").write_text(
    json.dumps(report, indent=2)
)

print("\nPASS: Observation coverage audit")
