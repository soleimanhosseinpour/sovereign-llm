"""Fine-tune with LoRA or QLoRA on the task's train split.

  python scripts/train.py --task pubmedqa --method lora  --out adapters/pubmedqa-lora
  python scripts/train.py --task pubmedqa --method qlora --out adapters/pubmedqa-qlora
  python scripts/train.py --task billsum  --method qlora --limit 2000 --out adapters/billsum-qlora
"""
import argparse
import json

from sovereign.finetune import train
from sovereign.tasks import get_task

p = argparse.ArgumentParser()
p.add_argument("--task", choices=["pubmedqa", "billsum"], required=True)
p.add_argument("--method", choices=["lora", "qlora"], required=True)
p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
p.add_argument("--out", required=True)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--r", type=int, default=16)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--batch-size", type=int, default=None, help="default: 2 on a 16 GB GPU, else 4")
p.add_argument("--grad-accum", type=int, default=None, help="default: 16 / batch size")
a = p.parse_args()

examples = get_task(a.task).load("train", a.limit or None)
info = train(a.model, examples, a.out, method=a.method, r=a.r, alpha=2 * a.r, lr=a.lr, epochs=a.epochs,
             batch_size=a.batch_size, grad_accum=a.grad_accum,
             max_len=1024 if a.task == "pubmedqa" else 2560)
print(json.dumps(info, indent=2))
