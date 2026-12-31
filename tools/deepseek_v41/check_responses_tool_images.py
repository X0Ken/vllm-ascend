# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check Responses tool image handling on a local DeepSeek V4.1 server."""

import argparse
import base64
import io
import os

import requests
from PIL import Image


def image_part(color: str) -> dict:
    data = io.BytesIO()
    Image.new("RGB", (224, 224), color).save(data, format="PNG")
    encoded = base64.b64encode(data.getvalue()).decode("ascii")
    return {"type": "input_image", "image_url": f"data:image/png;base64,{encoded}", "detail": "auto"}


def check(port: int, model: str) -> None:
    headers = {"Authorization": f"Bearer {os.environ['VLLM_API_KEY']}"}
    cases = [
        ("text", "blue", "blue"),
        ("image", [image_part("red")], "red"),
        ("mixed", [{"type": "input_text", "text": "Here is the sample."}, image_part("blue")], "blue"),
    ]
    for name, output, expected in cases:
        items = [
            {"role": "user", "content": "What color did the tool return? Answer in one English word."},
            {"type": "function_call", "name": "get_color", "call_id": "call_1", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": output},
        ]
        response = requests.post(
            f"http://127.0.0.1:{port}/v1/responses",
            headers=headers,
            json={"model": model, "input": items, "temperature": 0, "max_output_tokens": 512, "store": False},
            timeout=120,
            allow_redirects=False,
        )
        response.raise_for_status()
        result = response.json()
        answer = "".join(
            part["text"]
            for item in result["output"]
            if item["type"] == "message"
            for part in item["content"]
            if part["type"] == "output_text"
        )
        if result["status"] != "completed" or answer.strip().rstrip(".").lower() != expected:
            raise AssertionError(f"{name}: expected {expected}, got {answer!r} ({result['status']})")
        print(f"{name}: {answer.strip()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    check(args.port, args.model)
