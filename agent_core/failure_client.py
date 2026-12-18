import base64
import copy
import io
import json

from pathlib import Path
from urllib.request import (
    Request,
    build_opener,
    ProxyHandler
)

from PIL import Image


class FailureClient:

    def __init__(
        self,
        url="http://127.0.0.1:8003/v1/chat/completions",
        timeout=45
    ):

        self.url = url
        self.timeout = timeout

        self.opener = build_opener(
            ProxyHandler({})
        )

        path = Path(
            "data/agent_sft_v3/train.jsonl"
        )

        self.template = None

        with path.open() as f:

            for line in f:

                if not line.strip():
                    continue

                row = json.loads(line)

                if (
                    row["type"] == "failure_diagnosis"
                    and row["source"] ==
                        "controlled_perturbation"
                ):

                    self.template = row["messages"][:-1]
                    break

        assert self.template is not None

        parts = [
            item
            for message in self.template
            if isinstance(message["content"], list)
            for item in message["content"]
            if item["type"] == "image"
        ]

        assert len(parts) == 4

    @staticmethod
    def encode_image(array):

        buffer = io.BytesIO()

        Image.fromarray(array).convert("RGB").save(
            buffer,
            format="PNG"
        )

        encoded = base64.b64encode(
            buffer.getvalue()
        ).decode("ascii")

        return "data:image/png;base64," + encoded

    def __call__(self, req):

        assert len(req.images) == 4

        messages = copy.deepcopy(self.template)

        images = iter(req.images)

        for message in messages:

            if not isinstance(
                message["content"], list
            ):
                continue

            for i, part in enumerate(message["content"]):

                if part["type"] != "image":
                    continue

                message["content"][i] = {
                    "type": "image_url",
                    "image_url": {
                        "url": self.encode_image(
                            next(images)
                        )
                    }
                }

        payload = {
            "model": "Qwen2.5-VL-3B-Agent-V3-300",
            "messages": messages,
            "temperature": 0,
            "max_tokens": 160,
            "stream": False
        }

        request = Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json"
            },
            method="POST"
        )

        with self.opener.open(
            request,
            timeout=self.timeout
        ) as response:

            data = json.loads(response.read())

        raw = data["choices"][0]["message"]["content"]

        result = json.loads(raw)

        assert isinstance(result, dict)

        return result
