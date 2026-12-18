from agent_core.memory import FastMemory, SlowMemory

goal = "cream_cheese_in_basket"

m = SlowMemory(
    [goal],
    confirm_true=3,
    confirm_false=3,
    max_gap=40
)

def update(step, value, version=0):
    result = m.observe(
        step,
        version,
        {goal: value}
    )

    print(
        "Step:", step,
        "Input:", value,
        "Status:", m.states[goal].status,
        "Result:", result
    )

    return result


# Test 1: Transient positive must not confirm completion.
update(1, True)
update(2, True)
update(3, False)

assert not m.can_verify_completion(3)
assert m.states[goal].last_confirmed is None

print("PASS: Transient positive rejected")


# Test 2: Stable completion.
update(4, True)
update(5, True)
update(6, True)

assert m.can_verify_completion(6)

print("PASS: Stable confirmation")


# Test 3: Duplicate observation must not count.
result = update(6, False)

assert not result["accepted"]
assert m.can_verify_completion(6)

print("PASS: Duplicate observation rejected")


# Test 4: Confirmed goal becomes unsatisfied.
update(7, False)

assert m.states[goal].status == "SUSPECTED_REGRESSION"
assert not m.can_verify_completion(7)

update(8, False)
result = update(9, False)

assert m.states[goal].status == "REGRESSED"
assert result["events"][0]["event"] == "regressed"

print("PASS: Persistent regression detected")


# Test 5: Recovery.
update(10, True)
update(11, True)
result = update(12, True)

assert m.can_verify_completion(12)
assert result["events"][0]["event"] == "recovered"

print("PASS: Recovery confirmation")


# Test 6: Unknown observations.
update(13, None)

assert not m.can_verify_completion(13)
assert m.states[goal].last_confirmed is True

print("PASS: Historical and current states separated")


# Test 7: Plan version.
m.set_plan_version(1)

result = update(14, True, version=0)

assert not result["accepted"]

update(14, True, version=1)
update(15, True, version=1)
update(16, True, version=1)

assert m.can_verify_completion(16)

print("PASS: Stale plan result rejected")


# Test 8: Evidence freshness.
assert not m.can_verify_completion(100)

update(100, True, version=1)

assert not m.can_verify_completion(100)

print("PASS: Stale evidence rejected")


# Test 9: Fast Memory capacity.
fast = FastMemory(capacity=4)

for step in range(10):
    fast.append(step, 1, {"image": f"frame_{step}"})

assert len(fast.buffer) == 4
assert fast.recent(2)[0]["step"] == 8
assert fast.recent(2)[1]["step"] == 9

print("PASS: Fast Memory ring buffer")


# Test 10: Multi-goal completion requires every goal.
multi = SlowMemory(
    ["cream_cheese", "butter"],
    confirm_true=3
)

for step in range(1, 4):
    multi.observe(step, 0, {
        "cream_cheese": True,
        "butter": False
    })

assert not multi.can_verify_completion(3)

for step in range(4, 7):
    multi.observe(step, 0, {
        "cream_cheese": True,
        "butter": True
    })

assert multi.can_verify_completion(6)

print("PASS: Multi-goal completion")

print("\n========== ALL MEMORY TESTS PASSED ==========")
