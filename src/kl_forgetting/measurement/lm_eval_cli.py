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
        if not getattr(LLM.generate, "_kl_forgetting_patched", False):
            _orig_llm_generate = LLM.generate

            def _patched_llm_generate(
                self,  # type: ignore[no-untyped-def]
                prompts=None,  # type: ignore[no-untyped-def]
                sampling_params=None,  # type: ignore[no-untyped-def]
                prompt_token_ids=None,  # type: ignore[no-untyped-def]
                **kwargs,  # type: ignore[no-untyped-def]
            ):
                if prompts is None and prompt_token_ids is not None:
                    prompts = [{"prompt_token_ids": list(ids)} for ids in prompt_token_ids]
                return _orig_llm_generate(
                    self, prompts=prompts, sampling_params=sampling_params, **kwargs
                )

            _patched_llm_generate._kl_forgetting_patched = True  # type: ignore[attr-defined]
            LLM.generate = _patched_llm_generate  # type: ignore[method-assign]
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

        # Strip kwargs unsupported by vLLM >= 0.19 SamplingParams (e.g. ifeval's max_gen_toks)
        import inspect

        _orig_modify = vllm_mod.VLLM.modify_gen_kwargs
        _sp_params = set(inspect.signature(SamplingParams.__init__).parameters) - {"self"}

        def _patched_modify_gen_kwargs(kwargs: dict) -> dict:
            out = _orig_modify(dict(kwargs))
            out.pop("max_gen_toks", None)
            # Keep 'until' (handled by lm_eval before SamplingParams), drop unknown keys
            return {k: v for k, v in out.items() if k in _sp_params or k == "until"}

        vllm_mod.VLLM.modify_gen_kwargs = staticmethod(_patched_modify_gen_kwargs)  # type: ignore[method-assign]
    except ImportError:
        pass

    # 3b. HF fallback safety: transformers 5.x rejects temperature=0.0 when do_sample=False
    try:
        from lm_eval.models.huggingface import HFLM

        if not getattr(HFLM._model_generate, "_kl_forgetting_patched", False):
            _orig_hf_gen = HFLM._model_generate

            def _patched_hf_gen(self, context, max_length, stop, **generation_kwargs):  # type: ignore[no-untyped-def]
                kw = dict(generation_kwargs)
                if kw.get("do_sample") is False:
                    kw.pop("temperature", None)
                    kw.pop("top_p", None)
                return _orig_hf_gen(self, context, max_length, stop, **kw)

            _patched_hf_gen._kl_forgetting_patched = True  # type: ignore[attr-defined]
            HFLM._model_generate = _patched_hf_gen  # type: ignore[method-assign]
    except ImportError:
        pass

    # 4. Remap legacy un-namespaced HF dataset IDs (rejected by huggingface_hub >= 1.x)
    #    and strip deprecated trust_remote_code kwarg under datasets >= 4.x.
    try:
        import datasets

        _canon_map = {
            "hellaswag": "Rowan/hellaswag",
            "gsm8k": "openai/gsm8k",
            "openai_humaneval": "openai/openai_humaneval",
        }
        orig_load_dataset = datasets.load_dataset
        orig_load_builder = datasets.load_dataset_builder

        def _remap_args(path: str, kwargs: dict):  # type: ignore[no-untyped-def]
            mapped = _canon_map.get(path, path)
            kw = dict(kwargs)
            kw.pop("trust_remote_code", None)
            return mapped, kw

        def _patched_load_dataset(path: str, *args, **kwargs):  # type: ignore[no-untyped-def]
            mapped, kw = _remap_args(path, kwargs)
            return orig_load_dataset(mapped, *args, **kw)

        def _patched_load_builder(path: str, *args, **kwargs):  # type: ignore[no-untyped-def]
            mapped, kw = _remap_args(path, kwargs)
            return orig_load_builder(mapped, *args, **kw)

        datasets.load_dataset = _patched_load_dataset  # type: ignore[assignment]
        datasets.load_dataset_builder = _patched_load_builder  # type: ignore[assignment]
    except ImportError:
        pass

    # 5. Ensure nltk punkt/punkt_tab is available for IFEval sentence splitting
    try:
        import nltk

        for pkg in ("punkt", "punkt_tab"):
            try:
                nltk.data.find(f"tokenizers/{pkg}")
            except LookupError:
                nltk.download(pkg, quiet=True)
    except (ImportError, OSError) as exc:
        print(f"[lm_eval_cli] nltk setup skipped: {exc}")


def main() -> None:
    os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
    _apply_shims()
    from lm_eval.__main__ import cli_evaluate

    cli_evaluate()


if __name__ == "__main__":
    main()
