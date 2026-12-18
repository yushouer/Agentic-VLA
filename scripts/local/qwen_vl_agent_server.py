import time
import uuid
import json
import copy
import base64
import io
import threading
from pathlib import Path

import torch
from PIL import Image
from fastapi import FastAPI, HTTPException
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
)

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MODEL_NAME = "Qwen2.5-VL-3B-Agent-V3-300"
DEVICE = "cuda:0"

LOG_PATH = Path("results/day29/qwen_agent_server/requests.jsonl")
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

print("Loading Qwen-VL...", flush=True)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
    local_files_only=True,
    use_safetensors=True,
).to(DEVICE).eval()

from peft import PeftModel

ADAPTER = Path(
    "results/day19/agent_v3_balanced/step_0300"
).resolve()

assert ADAPTER.is_dir(), ADAPTER

model = PeftModel.from_pretrained(
    model,
    str(ADAPTER),
    is_trainable=False
).eval()

model.config.use_cache = True

print("PASS: V3-300 adapter loaded", flush=True)

processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    min_pixels=256 * 28 * 28,
    max_pixels=512 * 28 * 28,
    local_files_only=True,
    use_fast=False,
)

app = FastAPI(title="Local Qwen-VL Server")
lock = threading.Lock()

print("PASS: Model ready", flush=True)


def convert_messages(messages):
    converted = []
    images = []

    for message in messages:
        role = message["role"]
        content = message["content"]

        if isinstance(content, str):
            converted.append({
                "role": role,
                "content": content,
            })
            continue

        parts = []

        for item in content:
            if item["type"] == "text":
                parts.append({
                    "type": "text",
                    "text": item["text"],
                })

            elif item["type"] == "image_url":
                url = item["image_url"]["url"]

                if not url.startswith("data:image/"):
                    raise ValueError("Only Base64 images supported")

                raw = base64.b64decode(url.split(",", 1)[1])
                image = Image.open(io.BytesIO(raw)).convert("RGB")

                parts.append({
                    "type": "image",
                    "image": image,
                })

                images.append(image)

            else:
                raise ValueError("Unsupported content type")

        converted.append({
            "role": role,
            "content": parts,
        })

    return converted, images


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": DEVICE,
    }


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{
            "id": MODEL_NAME,
            "object": "model",
            "created": 0,
            "owned_by": "local",
        }],
    }


@app.post("/v1/chat/completions")
def chat_completions(request: dict):
    request_id = "chatcmpl-" + uuid.uuid4().hex

    if request.get("stream", False):
        raise HTTPException(400, "Streaming not supported")

    try:
        messages, images = convert_messages(request["messages"])
    except Exception as e:
        raise HTTPException(400, str(e)) from e

    max_tokens = request.get("max_completion_tokens")
    if max_tokens is None:
        max_tokens = request.get("max_tokens") or 512

    max_tokens = min(max(int(max_tokens), 1), 2048)
    temperature = float(request.get("temperature") or 0.0)

    with lock:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()

        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = processor(
            text=[text],
            images=images or None,
            padding=True,
            return_tensors="pt",
        ).to(DEVICE)

        config = copy.deepcopy(model.generation_config)
        config.max_new_tokens = max_tokens
        config.do_sample = temperature > 0

        if config.do_sample:
            config.temperature = temperature
        else:
            config.temperature = None
            config.top_p = None
            config.top_k = None

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                generation_config=config,
            )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        prompt_tokens = inputs.input_ids.shape[1]
        generated = output[:, prompt_tokens:]
        completion_tokens = generated.shape[1]

        answer = processor.batch_decode(
            generated,
            skip_special_tokens=True,
        )[0].strip()

        eos = config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        ended = generated[0, -1].item() in eos_ids

        finish_reason = (
            "length"
            if completion_tokens >= max_tokens and not ended
            else "stop"
        )

        record = {
            "request_id": request_id,
            "timestamp": time.time(),
            "images": len(images),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_sec": round(elapsed, 3),
            "peak_memory_gib": round(
                torch.cuda.max_memory_reserved() / 1024**3, 3
            ),
            "finish_reason": finish_reason,
            "response": answer,
        }

        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(json.dumps(record, ensure_ascii=False), flush=True)

    return {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_NAME,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": answer,
            },
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8003,
    )
