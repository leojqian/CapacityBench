"""Smoke test: plain chat + forced-capable tool call + throughput.

Usage: CB_BASE_URL=https://<workspace>--capacitybench-vllm-<cls>-serve.modal.run/v1 \
       CB_API_KEY=... python modal_serving/smoke.py <served-model-name>
"""
import json
import os
import sys
import time

from openai import OpenAI

model = sys.argv[1]
c = OpenAI(base_url=os.environ["CB_BASE_URL"], api_key=os.environ["CB_API_KEY"], timeout=900)

TOOLS = [{
    "type": "function",
    "function": {
        "name": "load_test",
        "description": "Run a load test of a Modal deployment config on the dev trace.",
        "parameters": {
            "type": "object",
            "properties": {
                "gpu": {"type": "string"},
                "max_batch_size": {"type": "integer"},
                "min_containers": {"type": "integer"},
            },
            "required": ["gpu", "max_batch_size", "min_containers"],
        },
    },
}]

t = time.time()
r = c.chat.completions.create(model=model, messages=[{"role": "user", "content": "Say hello in 5 words."}], max_tokens=4096)
print("plain:", repr(r.choices[0].message.content), f"{time.time()-t:.1f}s", r.usage.completion_tokens, "tok")

t = time.time()
r = c.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Call load_test with gpu H100, max_batch_size 8, min_containers 1."}],
    tools=TOOLS, max_tokens=4096)
m = r.choices[0].message
print("tool_calls:", json.dumps([tc.model_dump() for tc in (m.tool_calls or [])]), "finish:", r.choices[0].finish_reason, f"{time.time()-t:.1f}s")
assert m.tool_calls, "no tool call returned"

t = time.time()
r = c.chat.completions.create(model=model, messages=[{"role": "user", "content": "Write a 300 word essay on queueing theory."}], max_tokens=600)
dt = time.time() - t
print(f"throughput single stream: {r.usage.completion_tokens/dt:.1f} tok/s ({r.usage.completion_tokens} tok, {dt:.1f}s)")

from concurrent.futures import ThreadPoolExecutor
def one(_):
    return c.chat.completions.create(model=model, messages=[{"role": "user", "content": "Write a 300 word essay on queueing theory."}], max_tokens=600).usage.completion_tokens
t = time.time()
with ThreadPoolExecutor(8) as ex:
    n = sum(ex.map(one, range(8)))
dt = time.time() - t
print(f"throughput 8 concurrent: {n/dt:.1f} tok/s aggregate ({n} tok, {dt:.1f}s)")
