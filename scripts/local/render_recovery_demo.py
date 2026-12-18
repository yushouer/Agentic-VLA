from pathlib import Path

import cv2
import numpy as np

SOURCE = Path(
    "results/day30/hybrid_smoke/episode_30/"
    "recovery_segment.npz"
)

OUTPUT = Path(
    "results/demo_video/recovery_demo_raw.mp4"
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

WIDTH = 1280
HEIGHT = 720
FPS = 20

BG = (24, 20, 17)
PANEL = (40, 34, 29)
WHITE = (240, 240, 240)
GRAY = (175, 175, 175)
GREEN = (115, 220, 120)
RED = (90, 90, 245)
CYAN = (240, 210, 80)

FONT = cv2.FONT_HERSHEY_SIMPLEX


def text(frame, value, x, y,
         scale=0.65, color=WHITE, thickness=1):

    cv2.putText(
        frame, value, (x, y),
        FONT, scale, color, thickness,
        cv2.LINE_AA
    )


def draw_image(frame, image, x, y, size):

    image = np.asarray(image)

    assert image.ndim == 3
    assert image.shape[-1] == 3

    image = cv2.cvtColor(
        image.astype(np.uint8),
        cv2.COLOR_RGB2BGR
    )

    image = cv2.resize(
        image, (size, size),
        interpolation=cv2.INTER_CUBIC
    )

    frame[y:y+size, x:x+size] = image


def draw_goal(frame, name, value, y):

    text(frame, name, 875, y, 0.60)

    status = "SATISFIED" if value else "UNSATISFIED"
    color = GREEN if value else RED

    text(
        frame, status, 875, y+30,
        0.65, color, 2
    )


with np.load(SOURCE) as data:

    main_images = data["image"]
    wrist_images = data["wrist_image"]
    steps = data["steps"]
    pre = data["pre_predicates"]
    post = data["post_predicates"]

assert len(main_images) == len(wrist_images)
assert len(steps) == len(pre) == len(post)
assert len(steps) > 0

writer = cv2.VideoWriter(
    str(OUTPUT),
    cv2.VideoWriter_fourcc(*"mp4v"),
    FPS,
    (WIDTH, HEIGHT)
)

assert writer.isOpened()

for i, step in enumerate(steps):

    step = int(step)

    # Images represent pre-action observations.
    cheese, butter = map(bool, pre[i])

    frame = np.full(
        (HEIGHT, WIDTH, 3),
        BG,
        dtype=np.uint8
    )

    text(
        frame, "AGENTIC VLA",
        30, 42, 1.05, WHITE, 2
    )

    text(
        frame,
        "Stage-aware Closed-loop Recovery",
        30, 76, 0.70, GRAY
    )

    cv2.line(
        frame, (30, 92),
        (1250, 92), GRAY, 1
    )

    text(frame, "MAIN CAMERA", 30, 124)
    draw_image(frame, main_images[i], 30, 140, 490)

    text(frame, "WRIST CAMERA", 550, 124)
    draw_image(frame, wrist_images[i], 550, 140, 270)

    text(
        frame, "Task:",
        550, 450, 0.65, CYAN, 2
    )

    text(frame, "Put both objects", 550, 485)
    text(frame, "in the basket.", 550, 515)

    cv2.rectangle(
        frame, (850, 110),
        (1250, 630), PANEL, -1
    )

    text(
        frame, "SYSTEM STATUS",
        875, 150, 0.75, CYAN, 2
    )

    text(frame, f"Step: {step}", 875, 190)

    text(
        frame, "Policy: Recovery VLA",
        875, 225, 0.65, GREEN, 2
    )

    text(
        frame, "SIMULATOR GOAL STATES",
        875, 275, 0.62, GRAY
    )

    draw_goal(frame, "Cream cheese in basket", cheese, 310)
    draw_goal(frame, "Butter in basket", butter, 390)

    text(
        frame, "VLM DIAGNOSIS",
        875, 475, 0.65, CYAN, 2
    )

    text(frame, "Goal regression detected", 875, 510, 0.58)
    text(frame, "Recovery dispatched", 875, 540, 0.58)

    if cheese and butter:
        status = "GOALS SATISFIED"
        color = GREEN
    else:
        status = "RECOVERY IN PROGRESS"
        color = CYAN

    text(frame, status, 875, 590, 0.63, color, 2)

    progress = (i + 1) / len(steps)

    cv2.rectangle(
        frame, (30, 650),
        (1250, 660), PANEL, -1
    )

    cv2.rectangle(
        frame, (30, 650),
        (30 + int(1220 * progress), 660),
        CYAN, -1
    )

    text(
        frame,
        "Detect  >  Remember  >  Replan  >  Recover  >  Verify",
        30, 695, 0.72, WHITE
    )

    writer.write(frame)

# Final result is from the last recorded post-action state.
assert post[-1].all(), "Recovery segment did not finish successfully"

final_frame = frame.copy()

cv2.rectangle(
    final_frame, (850, 565),
    (1250, 630), PANEL, -1
)

text(
    final_frame, "FINAL STATE: [TRUE, TRUE]",
    875, 590, 0.57, GREEN, 2
)

text(
    final_frame, "RECOVERY VERIFIED",
    875, 615, 0.65, GREEN, 2
)

for _ in range(FPS * 2):
    writer.write(final_frame)

writer.release()

print("========== VIDEO GENERATED ==========")
print("Frames:", len(steps))
print("Step range:", int(steps[0]), int(steps[-1]))
print("Resolution:", WIDTH, HEIGHT)
print("FPS:", FPS)
print("Final predicates:", post[-1].tolist())
print("Output:", OUTPUT)
print("PASS: Recovery demo rendered")
