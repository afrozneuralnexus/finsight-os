"""Pluggable LLM backends.

* OpenAICompatibleLLM – any OpenAI-style /chat/completions endpoint (Hugging Face
  Inference Providers, Together, Groq, vLLM, Ollama, OpenAI, ...). Best fit for Streamlit Cloud.
* LocalHFLLM          – local Hugging Face model, 4-bit on CUDA (needs requirements-gpu.txt).
* None                – retrieval-only mode (handled in rag.py).
"""
from __future__ import annotations

import logging
import traceback

from .config import CFG

logger = logging.getLogger("finsight.llm")


class BaseLLM:
    name = "base"

    def generate(self, system_prompt: str, user_prompt: str) -> str:  # pragma: no cover
        raise NotImplementedError


class OpenAICompatibleLLM(BaseLLM):
    def __init__(self, base_url: str, api_key: str, model: str,
                 max_tokens: int = CFG.max_new_tokens, temperature: float = CFG.temperature):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=120)
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature
        self.name = f"api:{model}"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system_prompt},
                          {"role": "user", "content": user_prompt}],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            text = (resp.choices[0].message.content or "").strip()
            return text or "⚠️ The model returned an empty response."
        except Exception as e:
            logger.error("API generation failed: %s", e)
            return f"⚠️ LLM API error ({type(e).__name__}): {e}"


class LocalHFLLM(BaseLLM):
    """Local causal LM. Imports torch/transformers lazily so the app boots without them."""

    def __init__(self, model_name: str = CFG.local_model,
                 max_new_tokens: int = CFG.max_new_tokens, temperature: float = CFG.temperature):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.max_new_tokens, self.temperature = max_new_tokens, temperature
        self.name = f"local:{model_name}"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        cuda = torch.cuda.is_available()
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ) if cuda else None
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, device_map="auto", quantization_config=quant,
            torch_dtype=torch.bfloat16 if cuda else torch.float32,
        )
        self.model.generation_config.pad_token_id = self.tokenizer.pad_token_id

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        torch = self.torch
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}]
        try:
            inputs = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
            ).to(self.model.device)
            with torch.no_grad():
                out = self.model.generate(
                    **inputs, max_new_tokens=self.max_new_tokens,
                    do_sample=self.temperature > 0,
                    temperature=max(self.temperature, 1e-3), top_p=0.9,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            text = self.tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:],
                                         skip_special_tokens=True).strip()
            return text or "⚠️ The model returned an empty response."
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return "⚠️ Out of GPU memory. Shorten the question or use a smaller model."
        except Exception as e:
            logger.error("Generation failed: %s\n%s", e, traceback.format_exc())
            return f"⚠️ Generation error ({type(e).__name__}): {e}"


def local_backend_available() -> bool:
    try:
        import torch
        import transformers  # noqa: F401

        return bool(torch.cuda.is_available())
    except Exception:
        return False
