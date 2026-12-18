import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor


MODEL_ROOT = (
    Path.home()
    / ".cache/huggingface/hub"
    / "models--Qwen--Qwen2.5-VL-3B-Instruct"
    / "snapshots"
    / "66285546d2b821cf421d4f5eb2576359d3770cd3"
)

IGNORE_INDEX = -100


def load_processor():
    assert MODEL_ROOT.is_dir(), MODEL_ROOT

    processor = AutoProcessor.from_pretrained(
        str(MODEL_ROOT),
        local_files_only=True,
        use_fast=False,
        min_pixels=256 * 28 * 28,
        max_pixels=512 * 28 * 28,
    )

    return processor


class AgentDataCollator:

    def __init__(self, processor, max_length=2048):
        self.processor = processor
        self.max_length = max_length

    def __call__(self, features):

        # Pilot implementation: microbatch size = 1.
        assert len(features) == 1

        sample = features[0]
        messages = sample["messages"]

        assert messages[-1]["role"] == "assistant"

        # Read images in conversation order.
        images = []

        for message in messages:

            content = message["content"]

            if not isinstance(content, list):
                continue

            for part in content:

                if part["type"] == "image":

                    path = Path(part["image"])
                    assert path.is_file(), path

                    with Image.open(path) as img:
                        images.append(img.convert("RGB"))

        assert len(images) in [2, 4]

        # Full conversation including supervision answer.
        full_text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        # Prompt only, ending at the assistant generation boundary.
        prompt_text = self.processor.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True,
        )

        full_inputs = self.processor(
            text=[full_text],
            images=images,
            padding=False,
            truncation=False,
            return_tensors="pt",
        )

        prompt_inputs = self.processor(
            text=[prompt_text],
            images=images,
            padding=False,
            truncation=False,
            return_tensors="pt",
        )

        full_ids = full_inputs["input_ids"]
        prompt_ids = prompt_inputs["input_ids"]

        prompt_len = prompt_ids.shape[1]
        total_len = full_ids.shape[1]

        assert total_len > prompt_len

        # Verify exact prefix alignment before applying loss mask.
        assert torch.equal(
            full_ids[:, :prompt_len],
            prompt_ids
        ), f"Prompt prefix mismatch: {sample['id']}"

        assert torch.equal(
            full_inputs["image_grid_thw"],
            prompt_inputs["image_grid_thw"]
        )

        # Do not silently truncate multimodal inputs.
        assert total_len <= self.max_length, (
            sample["id"], total_len, self.max_length
        )

        labels = full_ids.clone()
        labels[:, :prompt_len] = IGNORE_INDEX

        labels[
            full_inputs["attention_mask"] == 0
        ] = IGNORE_INDEX

        # Mask tokens after the assistant end token.
        eos_id = self.processor.tokenizer.eos_token_id

        eos_positions = (
            full_ids[0, prompt_len:] == eos_id
        ).nonzero(as_tuple=True)[0]

        assert len(eos_positions) > 0, (
            "Assistant end token missing", sample["id"]
        )

        end_pos = prompt_len + int(eos_positions[0])

        labels[:, end_pos + 1:] = IGNORE_INDEX

        # Ensure the actual supervised answer matches source JSON.
        supervised = labels[0][labels[0] != IGNORE_INDEX]

        decoded = self.processor.tokenizer.decode(
            supervised.tolist(),
            skip_special_tokens=True
        )

        assert json.loads(decoded) == json.loads(
            messages[-1]["content"]
        ), sample["id"]

        # Check that visual tokens are excluded from direct loss.
        image_token_id = (
            self.processor.tokenizer.convert_tokens_to_ids(
                "<|image_pad|>"
            )
        )

        visual_mask = full_ids == image_token_id

        assert torch.all(
            labels[visual_mask] == IGNORE_INDEX
        )

        assert len(
            full_inputs["image_grid_thw"]
        ) == len(images)

        assert supervised.numel() > 0

        full_inputs["labels"] = labels

        return full_inputs
