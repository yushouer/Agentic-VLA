import time
import torch
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor
)
from qwen_vl_utils import process_vision_info

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

print("Loading Qwen2.5-VL...")

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
    local_files_only=True,
    use_safetensors=True
).to("cuda:0").eval()

processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    min_pixels=256 * 28 * 28,
    max_pixels=512 * 28 * 28,
    local_files_only=True
)

messages = [
    {
        "role": "system",
        "content": "You are a robot manipulation task planner."
    },
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": "results/day02/vlm_smoke/initial_frame.png"
            },
            {
                "type": "text",
                "text": (
                    "Task: put both the cream cheese box "
                    "and the butter in the basket.\n"
                    "Identify relevant objects in the image, "
                    "then decompose the task into short "
                    "pick-and-place subgoals.\n"
                    "Return concise JSON with keys "
                    "observation, reasoning, subgoals."
                )
            }
        ]
    }
]

text = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

image_inputs, video_inputs = process_vision_info(messages)

inputs = processor(
    text=[text],
    images=image_inputs,
    videos=video_inputs,
    padding=True,
    return_tensors="pt"
).to("cuda:0")

torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
start = time.perf_counter()

with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False
    )

torch.cuda.synchronize()
elapsed = time.perf_counter() - start

generated_ids = output[:, inputs.input_ids.shape[1]:]

answer = processor.batch_decode(
    generated_ids,
    skip_special_tokens=True
)[0]

print("\n========== VLM OUTPUT ==========")
print(answer)

print("\n========== PERFORMANCE ==========")
print("Input tokens:", inputs.input_ids.shape[1])
print("Generated tokens:", generated_ids.shape[1])
print(f"Inference time: {elapsed:.2f} s")
print(
    "Peak allocated memory:",
    round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    "GiB"
)
print(
    "Peak reserved memory:",
    round(torch.cuda.max_memory_reserved() / 1024**3, 2),
    "GiB"
)
print("PASS: Qwen-VL inference")
