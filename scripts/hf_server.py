"""Naive baseline server: plain transformers, one request at a time,
OpenAI-compatible streaming endpoint. Compare it with vLLM:

  python scripts/hf_server.py --model Qwen/Qwen2.5-3B-Instruct --port 8001            # KV cache on
  python scripts/hf_server.py --model Qwen/Qwen2.5-3B-Instruct --port 8001 --no-kv-cache
  vllm serve Qwen/Qwen2.5-3B-Instruct --port 8000                                     # continuous batching
"""
import argparse
import asyncio
import json
import threading
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from sovereign.backends import resolve_dtype

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
p.add_argument("--port", type=int, default=8001)
p.add_argument("--no-kv-cache", action="store_true")
a = p.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
dtype, label = resolve_dtype("16bit")  # bf16, or fp16 on a T4
print(f"[hf_server] loading {a.model} in {label}")
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, device_map="auto").eval()
lock = asyncio.Lock()  # one generation at a time: no batching
app = FastAPI()


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    text = tok.apply_chat_template(body["messages"], tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt").to(model.device)
    max_tokens = int(body.get("max_tokens", 256))

    async def stream():
        async with lock:
            streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
            kw = dict(**enc, max_new_tokens=max_tokens, do_sample=False, streamer=streamer,
                      use_cache=not a.no_kv_cache)
            th = threading.Thread(target=model.generate, kwargs=kw)
            th.start()
            n = 0
            for piece in streamer:
                n += len(tok.encode(piece, add_special_tokens=False))
                yield "data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}) + "\n\n"
                await asyncio.sleep(0)
            th.join()
            usage = {"completion_tokens": n}
            yield "data: " + json.dumps({"choices": [], "usage": usage, "created": time.time()}) + "\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


uvicorn.run(app, host="0.0.0.0", port=a.port)
