"""Two tasks with the same interface: build prompts, parse outputs, score.

* pubmedqa – biomedical yes/no/maybe QA (qiaojin/PubMedQA, pqa_labeled, 1000 expert-labelled).
             Fixed split: 500 train / 500 test (seeded). Metric: accuracy + macro-F1.
* billsum  – summarise US Congressional bills (FiscalNote/billsum). Metric: ROUGE-1/2/L.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

SYSTEM = "You are a careful assistant for professionals. Follow the output format exactly."


@dataclass
class Example:
    id: str
    prompt: str          # user message
    target: str          # gold label / reference summary


class Task:
    name: str
    max_new_tokens: int

    def load(self, split: str, limit: int | None = None) -> list[Example]:
        raise NotImplementedError

    def parse(self, output: str) -> str:
        return output.strip()

    def score(self, preds: list[str], examples: list[Example]) -> dict:
        raise NotImplementedError


# ---------------------------------------------------------------- PubMedQA
PQA_PROMPT = """Answer the research question using the abstract.

Abstract:
{context}

Question: {question}

Reply with exactly one word: yes, no, or maybe."""

LABELS = ("yes", "no", "maybe")


class PubMedQA(Task):
    name = "pubmedqa"
    max_new_tokens = 8

    def load(self, split: str, limit: int | None = None) -> list[Example]:
        from datasets import load_dataset

        ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
        rows = list(ds)
        random.Random(42).shuffle(rows)
        rows = rows[:500] if split == "train" else rows[500:]
        out = [Example(str(r["pubid"]),
                       PQA_PROMPT.format(context="\n".join(r["context"]["contexts"]), question=r["question"]),
                       r["final_decision"]) for r in rows]
        return out[:limit] if limit else out

    def parse(self, output: str) -> str:
        m = re.search(r"\b(yes|no|maybe)\b", output.lower())
        return m.group(1) if m else "invalid"

    def score(self, preds: list[str], examples: list[Example]) -> dict:
        golds = [e.target for e in examples]
        acc = sum(p == g for p, g in zip(preds, golds)) / len(golds)
        f1s = []
        for lab in LABELS:
            tp = sum(p == lab and g == lab for p, g in zip(preds, golds))
            fp = sum(p == lab and g != lab for p, g in zip(preds, golds))
            fn = sum(p != lab and g == lab for p, g in zip(preds, golds))
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        return {"accuracy": acc, "macro_f1": sum(f1s) / 3,
                "invalid_rate": sum(p == "invalid" for p in preds) / len(preds), "n": len(preds)}


# ---------------------------------------------------------------- BillSum
BILL_PROMPT = """Summarize the following US Congressional bill for a policy analyst in one
paragraph (3-6 sentences). State what the bill does, who it affects, and key requirements.

Bill text:
{text}

Summary:"""


def truncate_words(text: str, n: int) -> str:
    w = text.split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


class BillSum(Task):
    name = "billsum"
    max_new_tokens = 256

    def __init__(self, max_input_words: int = 1500):
        self.max_input_words = max_input_words

    def load(self, split: str, limit: int | None = None) -> list[Example]:
        from datasets import load_dataset

        ds = load_dataset("FiscalNote/billsum", split="train" if split == "train" else "test")
        if limit:
            ds = ds.shuffle(seed=42).select(range(min(limit, len(ds))))
        return [Example(str(i), BILL_PROMPT.format(text=truncate_words(r["text"], self.max_input_words)),
                        r["summary"]) for i, r in enumerate(ds)]

    def parse(self, output: str) -> str:
        return output.strip().removeprefix("Summary:").strip()

    def score(self, preds: list[str], examples: list[Example]) -> dict:
        from rouge_score import rouge_scorer

        sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeLsum"], use_stemmer=True)
        agg = {"rouge1": 0.0, "rouge2": 0.0, "rougeLsum": 0.0}
        for p, e in zip(preds, examples):
            s = sc.score(e.target, p)
            for k in agg:
                agg[k] += s[k].fmeasure
        out = {k: v / len(preds) for k, v in agg.items()}
        out["mean_words"] = sum(len(p.split()) for p in preds) / len(preds)
        out["n"] = len(preds)
        return out


TASKS = {"pubmedqa": PubMedQA, "billsum": BillSum}


def get_task(name: str) -> Task:
    return TASKS[name]()
