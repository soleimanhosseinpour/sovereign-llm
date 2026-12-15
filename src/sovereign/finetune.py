"""LoRA vs QLoRA fine-tuning with identical data and hyper-parameters.

LoRA  – base model in bf16, train low-rank adapters (r=16) on attention + MLP projections.
QLoRA – base model quantized to 4-bit NF4 (frozen), same adapters trained on top.
QLoRA needs roughly a third of the memory of LoRA for the base weights; the
experiment measures what that costs in quality and speed on this data.

On GPUs without native bf16 (the free Colab T4) training runs in fp16 mixed precision
instead; the adapters themselves are kept in fp32 by PEFT, so this is stable.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

from .tasks import SYSTEM, Example

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def to_chat_records(examples: list[Example]) -> list[dict]:
    """Conversational prompt/completion records: TRL then computes the loss on the
    completion only, so the model learns the answer, not to reproduce the prompt."""
    return [{"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": e.prompt}],
             "completion": [{"role": "assistant", "content": e.target}]} for e in examples]


def train(model_id: str, examples: list[Example], out_dir: str, method: str = "lora",
          r: int = 16, alpha: int = 32, lr: float = 2e-4, epochs: int = 2, batch_size: int | None = None,
          grad_accum: int | None = None, max_len: int = 2048) -> dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    from .backends import gpu_has_bf16

    use_bf16 = gpu_has_bf16()
    half = torch.bfloat16 if use_bf16 else torch.float16
    if batch_size is None:  # same effective batch (16) everywhere; smaller steps on 16 GB cards
        small_gpu = torch.cuda.get_device_properties(0).total_memory < 20e9
        batch_size = 2 if small_gpu else 4
    if grad_accum is None:
        grad_accum = 16 // batch_size

    # warm up over the first 3% of optimizer steps (an integer works in every transformers version;
    # warmup_ratio was removed in transformers 5)
    steps_per_epoch = math.ceil(len(examples) / (batch_size * grad_accum))
    warmup_steps = max(1, round(0.03 * steps_per_epoch * epochs))

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch.cuda.reset_peak_memory_stats()
    if method == "qlora":
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=half)
        model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=half, device_map="auto")

    peft_cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, target_modules=TARGET_MODULES,
                          task_type="CAUSAL_LM")
    cfg = SFTConfig(output_dir=out_dir, num_train_epochs=epochs, per_device_train_batch_size=batch_size,
                    gradient_accumulation_steps=grad_accum, learning_rate=lr, lr_scheduler_type="cosine",
                    warmup_steps=warmup_steps, logging_steps=10, save_strategy="no", bf16=use_bf16, fp16=not use_bf16,
                    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                    max_length=max_len, report_to=[], seed=42)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=Dataset.from_list(to_chat_records(examples)),
                         processing_class=tok, peft_config=peft_cfg)
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    t0 = time.time()
    result = trainer.train()
    info = {"method": method, "model": model_id, "precision": "bf16" if use_bf16 else "fp16",
            "gpu": torch.cuda.get_device_name(0), "batch_size": batch_size, "grad_accum": grad_accum,
            "r": r, "alpha": alpha, "lr": lr, "epochs": epochs,
            "train_examples": len(examples), "trainable_params": trainable, "total_params": total,
            "trainable_pct": 100 * trainable / total, "train_seconds": time.time() - t0,
            "peak_train_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
            "final_train_loss": result.training_loss}
    trainer.model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    Path(out_dir, "train_info.json").write_text(json.dumps(info, indent=2))
    return info
