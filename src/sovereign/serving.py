"""Serving benchmark: send many concurrent requests to an OpenAI-compatible
endpoint (vLLM, or the naive HF server in scripts/hf_server.py) and measure
throughput, time-to-first-token and end-to-end latency percentiles.

vLLM's continuous batching adds new requests to the running batch at every
decoding step and its PagedAttention KV cache avoids reserving memory for the
maximum length, so throughput keeps rising with concurrency. A naive server
that handles one request at a time saturates at concurrency 1.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class RequestResult:
    ok: bool
    latency_s: float
    ttft_s: float | None
    output_tokens: int


async def openai_stream_request(client, base_url: str, model: str, prompt: str, max_tokens: int
                                ) -> RequestResult:
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
               "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    ttft, n_tok = None, 0
    try:
        async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload, timeout=600) as r:
            if r.status_code != 200:
                return RequestResult(False, time.perf_counter() - t0, None, 0)
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line.endswith("[DONE]"):
                    continue
                chunk = json.loads(line[6:])
                if chunk.get("usage"):
                    n_tok = chunk["usage"].get("completion_tokens", n_tok)
                delta = (chunk.get("choices") or [{}])[0].get("delta", {})
                if delta.get("content") and ttft is None:
                    ttft = time.perf_counter() - t0
    except Exception:  # noqa: BLE001 - a failed request is recorded, not raised
        return RequestResult(False, time.perf_counter() - t0, None, 0)
    return RequestResult(True, time.perf_counter() - t0, ttft, n_tok)


async def run_load(send: Callable[[str], Awaitable[RequestResult]], prompts: list[str],
                   concurrency: int) -> dict:
    sem = asyncio.Semaphore(concurrency)
    results: list[RequestResult] = []

    async def one(p):
        async with sem:
            results.append(await send(p))

    t0 = time.perf_counter()
    await asyncio.gather(*(one(p) for p in prompts))
    wall = time.perf_counter() - t0
    return summarize(results, wall, concurrency)


def summarize(results: list[RequestResult], wall_s: float, concurrency: int) -> dict:
    ok = [r for r in results if r.ok]
    lat = np.array([r.latency_s for r in ok]) if ok else np.array([np.nan])
    ttft = np.array([r.ttft_s for r in ok if r.ttft_s is not None]) if ok else np.array([np.nan])
    toks = sum(r.output_tokens for r in ok)
    return {"concurrency": concurrency, "requests": len(results), "errors": len(results) - len(ok),
            "wall_s": wall_s, "requests_per_s": len(ok) / wall_s if wall_s else 0.0,
            "output_tokens_per_s": toks / wall_s if wall_s else 0.0,
            "latency_p50_s": float(np.nanpercentile(lat, 50)), "latency_p95_s": float(np.nanpercentile(lat, 95)),
            "latency_p99_s": float(np.nanpercentile(lat, 99)),
            "ttft_p50_s": float(np.nanpercentile(ttft, 50)) if len(ttft) else None,
            "ttft_p95_s": float(np.nanpercentile(ttft, 95)) if len(ttft) else None}
