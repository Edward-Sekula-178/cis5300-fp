"""Compatibility launcher for lm-evaluation-harness under transformers >= 5.x, vLLM >= 0.19, and Qwen3.

Applies three minimal runtime shims before delegating to `lm_eval.__main__.cli_evaluate`:
1. Restores `transformers.AutoModelForVision2Seq` (alias of `AutoModelForImageTextToText`)
   both on the module and on `transformers.utils.import_utils._LazyModule.__getattr__`,
   which `lm-eval==0.4.7` imports unconditionally in `lm_eval.models.hf_vlms`.
2. Populates `LLM`, `SamplingParams`, `LoRARequest`, and `get_tokenizer` on
   `lm_eval.models.vllm_causallms` (which `lm-eval==0.4.7` silently skips when `ray` is
   not installed, even for single-node `data_parallel_size=1` vLLM evaluation).
3. Defaults `enable_thinking=False` in `PreTrainedTokenizerBase.apply_chat_template`
   so Qwen3 evaluations run deterministically with thinking mode disabled as specified
   in the study protocol.
"""

from __future__ import annotations

import os


def _apply_shims() -> None:
    import transformers
    from transformers import AutoTokenizer
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    from transformers.utils.import_utils import _LazyModule

    # 1. transformers 5.x compatibility for lm-eval==0.4.7
    alias = getattr(transformers, "AutoModelForImageTextToText", object)
    orig_getattr = _LazyModule.__getattr__

    def _patched_lazy_getattr(self, name: str):  # type: ignore[no-untyped-def]
        if name == "AutoModelForVision2Seq":
            return alias
        return orig_getattr(self, name)

    _LazyModule.__getattr__ = _patched_lazy_getattr  # type: ignore[method-assign]
    transformers.AutoModelForVision2Seq = alias  # type: ignore[attr-defined]
    if hasattr(transformers, "_objects") and isinstance(transformers._objects, dict):
        transformers._objects["AutoModelForVision2Seq"] = alias

    # 2. Qwen3 thinking-disabled chat template default
    orig_apply = PreTrainedTokenizerBase.apply_chat_template

    def _patched_apply_chat_template(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        if "enable_thinking" not in kwargs:
            kwargs["enable_thinking"] = False
        return orig_apply(self, *args, **kwargs)

    PreTrainedTokenizerBase.apply_chat_template = _patched_apply_chat_template  # type: ignore[method-assign]

    # 3. Bind vLLM symbols in lm_eval.models.vllm_causallms even without ray installed
    try:
        import lm_eval.models.vllm_causallms as vllm_mod
        from vllm import LLM, SamplingParams

        vllm_mod.LLM = LLM  # type: ignore[attr-defined]
        vllm_mod.SamplingParams = SamplingParams  # type: ignore[attr-defined]
        try:
            from vllm.lora.request import LoRARequest

            vllm_mod.LoRARequest = LoRARequest  # type: ignore[attr-defined]
        except ImportError:
            pass

        def _get_tokenizer(
            tokenizer_name: str,
            *args,  # type: ignore[no-untyped-def]
            tokenizer_mode: str = "auto",
            trust_remote_code: bool = False,
            revision: str | None = None,
            **kwargs,  # type: ignore[no-untyped-def]
        ):
            del args, tokenizer_mode
            return AutoTokenizer.from_pretrained(
                tokenizer_name,
                trust_remote_code=trust_remote_code,
                revision=revision,
                **kwargs,
            )

        vllm_mod.get_tokenizer = _get_tokenizer  # type: ignore[attr-defined]
    except ImportError:
        pass


def main() -> None:
    os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
    _apply_shims()
    from lm_eval.__main__ import cli_evaluate

    cli_evaluate()


if __name__ == "__main__":
    main()
