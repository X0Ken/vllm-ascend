# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check the QC vLLM core prompt patch inside a P20-based runtime."""

import sys
from types import SimpleNamespace

from tokenizers.decoders import DecodeStream
from vllm import SamplingParams
from vllm.exceptions import VLLMValidationError
from vllm.renderers.base import BaseRenderer
from vllm.tokenizers.deepseek_v41 import DeepseekV41Tokenizer
from vllm.v1.engine.detokenizer import FastIncrementalDetokenizer
from vllm.v1.token_buffer import TokenBuffer


def main(model: str) -> None:
    tokenizer = DeepseekV41Tokenizer.from_pretrained(model)
    assert hasattr(tokenizer, "_qc_skip_ids")
    renderer = SimpleNamespace(tokenizer=tokenizer, model_config=SimpleNamespace(get_vocab_size=lambda: len(tokenizer)))
    limit = max(tokenizer.max_token_id, len(tokenizer) - 1)
    for ids in ([], [0, limit], [1, -1], [limit + 1, 2]):
        for sequence in (ids, TokenBuffer(ids)):
            try:
                BaseRenderer.validate_token_ids(renderer, sequence)
            except VLLMValidationError:
                assert any(i < 0 or i > limit for i in ids)
            else:
                assert all(0 <= i <= limit for i in ids)

    text = "机器学习与 UTF-8 🌐🦦\n e\u0301 你好！"
    ids = tokenizer.encode(text * 4, add_special_tokens=False)
    special = tokenizer.all_special_ids[0]
    count = 0
    for skip in (False, True):
        for split in range(1, len(ids)):
            for padding in ([], [special] * 35):
                prompt = TokenBuffer(ids[:split] + padding)
                request = SimpleNamespace(
                    request_id="test", prompt_token_ids=prompt, sampling_params=SamplingParams(skip_special_tokens=skip)
                )
                actual = FastIncrementalDetokenizer(tokenizer, request)
                reference = DecodeStream(ids=prompt, skip_special_tokens=skip)
                for token in ids[split : split + 8]:
                    expected = reference.step(tokenizer._tokenizer, token) or ""
                    assert actual.decode_next(token) == expected, (skip, split, padding, token)
                count += 1
    print(f"Passed token range checks and {count} incremental decode cases")


if __name__ == "__main__":
    main(sys.argv[1])
