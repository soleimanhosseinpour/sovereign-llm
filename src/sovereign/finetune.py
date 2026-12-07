"""LoRA vs QLoRA fine-tuning with identical data and hyper-parameters.

LoRA  – base model in bf16, train low-rank adapters (r=16) on attention + MLP projections.
QLoRA – base model quantized to 4-bit NF4 (frozen), same adapters trained on top.
QLoRA needs roughly a third of the memory of LoRA for the base weights; the
experiment measures what that costs in quality and speed on this data.
"""
from __future__ import annotations

import json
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
          r: int = 16, alpha: int = 32, lr: float = 2e-4, epochs: int = 2, batch_size: int = 4,
          grad_accum: int = 4, max_len: int = 2048) -> dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch.cuda.reset_peak_memory_stats()
    if method == "qlora":
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
        model.gradient_checkpointing_enable()

    peft_cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, target_modules=TARGET_MODULES,
                          task_type="CAUSAL_LM")
    cfg = SFTConfig(output_dir=out_dir, num_train_epochs=epochs, per_device_train_batch_size=batch_size,
                    gradient_accumulation_steps=grad_accum, learning_rate=lr, lr_scheduler_type="cosine",
                    warmup_ratio=0.03, logging_steps=10, save_strategy="no", bf16=True,
                    max_length=max_len, report_to=[], seed=42)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=Dataset.from_list(to_chat_records(examples)),
                         processing_class=tok, peft_config=peft_cfg)
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    t0 = time.time()
    result = trainer.train()
    info = {"method": method, "model": model_id, "r": r, "alpha": alpha, "lr": lr, "epochs": epochs,
            "train_examples": len(examples), "trainable_params": trainable, "total_params": total,
            "trainable_pct": 100 * trainable / total, "train_seconds": time.time() - t0,
            "peak_train_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
            "final_train_loss": result.training_loss}
    trainer.model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    Path(out_dir, "train_info.json").write_text(json.dumps(info, indent=2))
    return info
