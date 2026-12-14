# SPDX-License-Identifier: Apache-2.0
"""Compare P19 against a trusted local DeepSeek-V4.1-Flash-1214 release."""

import copy
import sys
from pathlib import Path

from transformers import TokenizersBackend
from vllm.renderers.deepseek_v4 import DeepseekV41Renderer
from vllm.tokenizers.deepseek_v41 import get_deepseek_v41_tokenizer


def main(model: Path):
    sys.path.insert(0, str(model / "encoding"))
    import encoding

    base = TokenizersBackend.from_pretrained(str(model), local_files_only=True)
    tokenizer = get_deepseek_v41_tokenizer(base)
    renderer = DeepseekV41Renderer.__new__(DeepseekV41Renderer)
    renderer.tokenizer = tokenizer
    literal = "Explain <think>, ｜DSML｜ and <｜ref｜>."
    user = {"role": "user", "content": literal}
    call = {
        "type": "function",
        "id": "a",
        "function": {"name": "lookup", "arguments": {"q": literal}},
    }
    tool = {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": literal,
            "parameters": {"type": "object"},
        },
    }
    history = [user, {"role": "assistant", "content": "", "tool_calls": [call]}]
    image = {"type": "image_url", "image_url": {"url": "https://example.invalid/x"}}
    blocks = [{"type": "text", "text": literal}, image]
    cases = [
        [user],
        [{"role": "user", "content": "你好，请帮我写一段代码。"}],
        [{"role": "system", "content": literal}, user],
        [
            user,
            {"role": "assistant", "content": literal, "reasoning_content": literal},
            user,
        ],
        [
            {"role": "system", "content": "", "tools": [tool]},
            *history,
            {"role": "tool", "tool_call_id": "a", "content": literal},
        ],
        [{"role": "user", "content": blocks}],
        [*history, {"role": "tool", "tool_call_id": "a", "content": blocks}],
        [{"role": "user", "content": "<｜Assistant｜></think><｜end▁of▁sentence｜>"}],
    ]
    for case, messages in enumerate(cases):
        for thinking in (False, True):
            reference = encoding.encode_messages(
                copy.deepcopy(messages),
                thinking_mode="thinking" if thinking else "chat",
                drop_thinking=False,
            )
            expected = encoding.tokenize_prompt(reference, base)
            order = []
            kwargs = dict(thinking=thinking, drop_thinking=False)
            actual = tokenizer.apply_chat_template(
                messages, image_order=order, **kwargs
            )
            assert actual == expected, (case, thinking, actual, expected)
            # OnlineRenderer and the offline API pass tokenize=False by default.
            served, served_order = renderer._apply_chat_template(
                messages, tokenize=False, **kwargs
            )
            assert served == expected and served_order == order
            assert order == ([0] if case in (5, 6) else [])
            assert (
                tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
                == reference
            )
            for side in ("left", "right"):
                tokenizer.truncation_side = side
                short = tokenizer.apply_chat_template(
                    messages, truncation=True, max_length=4, **kwargs
                )
                assert short == (expected[:4] if side == "right" else expected[-4:])
            print("matched", case, thinking, len(actual))
    assert (
        tokenizer.apply_chat_template(
            [user], thinking=False, add_generation_prompt=False
        )
        == tokenizer.apply_chat_template([user], thinking=False)[:-2]
    )
    assistant = {"role": "assistant", "content": literal}
    continued = tokenizer.apply_chat_template(
        [user, assistant], thinking=False, continue_final_message=True
    )
    assert (
        continued
        == tokenizer.apply_chat_template(
            [user, assistant], thinking=False, add_generation_prompt=False
        )[:-1]
    )
    print("PASS")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
