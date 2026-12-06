"""Fixed chat template enforcement for Qwen3 with thinking disabled everywhere."""

from __future__ import annotations

from typing import Any

from kl_forgetting.utils.hashing import sha256_object

# Canonical ChatML template matching Qwen3 instruct with thinking strictly disabled.
# Includes Qwen3's official empty <think></think> prefix so thinking mode never triggers.
# Frozen across all sizes (S1-S5), training, KL probes, and lm-evaluation-harness runs.
FIXED_QWEN3_CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}"
    "{%- endif %}"
)

FIXED_CHAT_TEMPLATE_HASH = sha256_object({"template": FIXED_QWEN3_CHAT_TEMPLATE, "enable_thinking": False})


def format_chat_messages(
    messages: list[dict[str, str]],
    add_generation_prompt: bool = True,
    tokenizer: Any | None = None,
) -> str:
    """Render messages with the study's fixed, no-thinking chat template.

    If a HuggingFace tokenizer is provided, validates and applies the exact fixed
    template with enable_thinking=False so Qwen3 never emits <think>...</think>.
    """
    if tokenizer is not None:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
            chat_template=FIXED_QWEN3_CHAT_TEMPLATE,
        )

    parts: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


def make_prompt_messages(user_prompt: str, system_prompt: str | None = None) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_prompt})
    return msgs
