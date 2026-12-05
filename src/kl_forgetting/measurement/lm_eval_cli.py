"""Compatibility launcher for lm-evaluation-harness under transformers >= 5.x and Qwen3.

Applies two minimal runtime shims before delegating to `lm_eval.__main__.cli_evaluate`:
1. Restores `transformers.AutoModelForVision2Seq` (alias of `AutoModelForImageTextToText`),
   which `lm-eval==0.4.7` imports unconditionally in `lm_eval.models.hf_vlms`.
2. Defaults `enable_thinking=False` in `PreTrainedTokenizerBase.apply_chat_template`
   so Qwen3 evaluations run deterministically with thinking mode disabled as specified
   in the study protocol.
"""

from __future__ import annotations

import os


def _apply_shims() -> None:
    import transformers
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

    if not hasattr(transformers, "AutoModelForVision2Seq"):
        alias = getattr(transformers, "AutoModelForImageTextToText", object)
        transformers.AutoModelForVision2Seq = alias  # type: ignore[attr-defined]

    orig_apply = PreTrainedTokenizerBase.apply_chat_template

    def _patched_apply_chat_template(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        if "enable_thinking" not in kwargs:
            kwargs["enable_thinking"] = False
        return orig_apply(self, *args, **kwargs)

    PreTrainedTokenizerBase.apply_chat_template = _patched_apply_chat_template  # type: ignore[method-assign]


def main() -> None:
    os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
    _apply_shims()
    from lm_eval.__main__ import cli_evaluate

    cli_evaluate()


if __name__ == "__main__":
    main()
