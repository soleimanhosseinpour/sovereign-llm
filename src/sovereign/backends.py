"""Generation backends with one interface: generate(list of user prompts) -> list of strings.

* HFBackend     – transformers, optional bitsandbytes 8-bit / 4-bit (NF4) and a LoRA adapter.
                  Reports peak GPU memory and tokens/s.
* VLLMBackend   – vLLM offline engine (continuous batching + PagedAttention KV cache).
* GeminiBackend – the API reference model.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from .tasks import SYSTEM


@dataclass
class GenStats:
    seconds: float = 0.0
    output_tokens: int = 0
    peak_mem_gb: float | None = None
    extra: dict = field(default_factory=dict)

    @property
    def tokens_per_s(self) -> float:
        return self.output_tokens / self.seconds if self.seconds else 0.0


class Backend:
    name = "base"
    stats: GenStats

    def generate(self, prompts: list[str], max_new_tokens: int) -> list[str]:
        raise NotImplementedError


def gpu_has_bf16() -> bool:
    """True on Ampere or newer (A100, L4, RTX 30xx+). A T4 (compute capability 7.5) has no
    native bf16; torch.cuda.is_bf16_supported() can still say True there (emulation), so
    the compute capability is checked directly."""
    import torch

    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def resolve_dtype(name: str):
    """Map '16bit' / 'bf16' / 'fp16' to (torch dtype, label). '16bit' and 'bf16' fall back to
    fp16 on GPUs without native bf16 (e.g. the free Colab T4); the label shows what was used."""
    import torch

    if name == "fp16" or (name in ("16bit", "bf16") and not gpu_has_bf16()):
        if name == "bf16":
            print("[sovereign] this GPU has no native bf16 -> using fp16 instead")
        return torch.float16, "fp16"
    return torch.bfloat16, "bf16"


def _messages(prompt: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


class HFBackend(Backend):
    def __init__(self, model_id: str, quant: str = "16bit", adapter: str | None = None,
                 batch_size: int = 8, use_cache: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        half, _ = resolve_dtype("16bit")
        kw: dict = {"device_map": "auto"}
        if quant == "8bit":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            label = "8bit"
        elif quant == "4bit":
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=half)
            label = "4bit"
        elif quant in ("16bit", "bf16", "fp16"):
            kw["torch_dtype"], label = resolve_dtype(quant)
        else:
            raise ValueError(f"unknown precision {quant!r}: use 16bit, bf16, fp16, 8bit or 4bit")
        self.precision = label
        self.name = f"hf/{model_id}/{label}" + (f"+{os.path.basename(adapter)}" if adapter else "")
        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.batch_size, self.use_cache = batch_size, use_cache
        self.stats = GenStats()
        self.load_mem_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else None

    def generate(self, prompts: list[str], max_new_tokens: int) -> list[str]:
        torch = self.torch
        outs: list[str] = []
        t0 = time.perf_counter()
        for i in range(0, len(prompts), self.batch_size):
            texts = [self.tok.apply_chat_template(_messages(p), tokenize=False, add_generation_prompt=True)
                     for p in prompts[i : i + self.batch_size]]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                          use_cache=self.use_cache, pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            self.stats.output_tokens += int((new != self.tok.pad_token_id).sum())
            outs.extend(self.tok.batch_decode(new, skip_special_tokens=True))
        self.stats.seconds += time.perf_counter() - t0
        if torch.cuda.is_available():
            self.stats.peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9
        return outs


class VLLMBackend(Backend):
    def __init__(self, model_id: str, quantization: str | None = None, lora: str | None = None,
                 gpu_memory_utilization: float = 0.85, max_model_len: int = 4096):
        from vllm import LLM, SamplingParams

        dtype = "auto" if gpu_has_bf16() else "half"  # vLLM refuses bf16 on a T4

        self.SamplingParams = SamplingParams
        self.lora = lora
        self.llm = LLM(model=model_id, quantization=quantization, enable_lora=bool(lora),
                       gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len,
                       enable_prefix_caching=True, dtype=dtype)
        self.name = f"vllm/{model_id}" + (f"/{quantization}" if quantization else "")
        self.stats = GenStats()

    def generate(self, prompts: list[str], max_new_tokens: int) -> list[str]:
        sp = self.SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        kw = {}
        if self.lora:
            from vllm.lora.request import LoRARequest

            kw["lora_request"] = LoRARequest("adapter", 1, self.lora)
        t0 = time.perf_counter()
        res = self.llm.chat([_messages(p) for p in prompts], sp, use_tqdm=False, **kw)
        self.stats.seconds += time.perf_counter() - t0
        self.stats.output_tokens += sum(len(r.outputs[0].token_ids) for r in res)
        return [r.outputs[0].text for r in res]


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class GeminiBackend(Backend):
    """API reference (default: gemini-3.5-flash-lite; set GEMINI_MODEL to change it).

    Details that matter for a fair comparison:

    * Thinking models spend output tokens on reasoning before answering, so a short limit can
      return an empty answer. Gemini 2.5 Flash models get thinking_budget=0 (GEMINI_THINKING_BUDGET
      overrides it); newer models keep their default thinking and get a large output limit.
      Set GEMINI_THINKING_LEVEL (e.g. "low") to change that for Gemini 3+ models.
    * A request that still fails after retries is scored as a wrong answer, so failures are
      counted in stats.extra["api_errors"] and reported. On the free tier set GEMINI_SLEEP_S
      (e.g. 6) to stay under the per-minute limit.
    * Errors that retrying cannot fix (wrong model name, bad key) stop the run at once.
    """

    def __init__(self, model: str | None = None, sleep_s: float | None = None):
        from google import genai

        self.client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.name = f"api/{self.model}"
        self.sleep_s = float(os.environ.get("GEMINI_SLEEP_S", "0")) if sleep_s is None else sleep_s
        budget = os.environ.get("GEMINI_THINKING_BUDGET")
        is_25_flash = "2.5" in self.model and "flash" in self.model
        self.thinking_budget = int(budget) if budget is not None else (0 if is_25_flash else None)
        self.thinking_level = os.environ.get("GEMINI_THINKING_LEVEL")
        self.stats = GenStats(extra={"api_errors": 0, "empty_answers": 0})

    def _config(self, max_new_tokens: int):
        from google.genai import types

        think = {}
        if self.thinking_budget is not None:
            think["thinking_budget"] = self.thinking_budget
        if self.thinking_level:
            think["thinking_level"] = self.thinking_level
        kw = {"thinking_config": types.ThinkingConfig(**think)} if think else {}
        # with thinking left on, leave plenty of room so the answer itself is never cut off
        limit = max(max_new_tokens, 64) * 4 if self.thinking_budget == 0 else max(max_new_tokens * 4, 4096)
        return types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.0,
                                           max_output_tokens=limit, **kw)

    def generate(self, prompts: list[str], max_new_tokens: int) -> list[str]:
        cfg = self._config(max_new_tokens)
        outs = []
        t0 = time.perf_counter()
        for i, p in enumerate(prompts):
            for attempt in range(6):
                try:
                    r = self.client.models.generate_content(model=self.model, contents=p, config=cfg)
                    text = r.text or ""
                    if not text.strip():
                        self.stats.extra["empty_answers"] += 1
                    outs.append(text)
                    um = getattr(r, "usage_metadata", None)
                    self.stats.output_tokens += getattr(um, "candidates_token_count", 0) or 0
                    break
                except Exception as e:
                    code = getattr(e, "code", None)
                    if isinstance(code, int) and 400 <= code < 500 and code not in (408, 429):
                        raise SystemExit(f"[gemini] stopping: error {code} cannot be fixed by retrying "
                                         f"(check GEMINI_MODEL and GEMINI_API_KEY): {str(e)[:300]}") from e
                    if attempt == 5:
                        outs.append("")
                        self.stats.extra["api_errors"] += 1
                        print(f"[gemini] request {i} failed after retries: {str(e)[:200]}")
                    else:
                        time.sleep(2 ** (attempt + 1))  # 2, 4, 8, 16, 32 s
            time.sleep(self.sleep_s)
        self.stats.seconds += time.perf_counter() - t0
        return outs


def load_backend(spec: str, **kw) -> Backend:
    """hf:<model>[@16bit|bf16|fp16|8bit|4bit]  vllm:<model>  gemini[:model]

    16bit = bf16 where the GPU supports it, otherwise fp16 (T4)."""
    kind, _, rest = spec.partition(":")
    if kind == "hf":
        model, _, quant = rest.partition("@")
        return HFBackend(model, quant or "16bit", **kw)
    if kind == "vllm":
        return VLLMBackend(rest, **kw)
    if kind == "gemini":
        return GeminiBackend(rest or None)
    raise ValueError(spec)
