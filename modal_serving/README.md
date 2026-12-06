# CapacityBench: open-weight model serving (vLLM on Modal)

Two OpenAI-compatible endpoints, tool calling enabled, one H100 each, scale to zero.

| served model name | HF repo @ revision | tool parser | endpoint class |
|---|---|---|---|
| `gpt-oss-20b` | `openai/gpt-oss-20b` @ `6cee5e81ee83917806bbde320786a8fb61efebee` | `openai` | `GptOss` |
| `qwen3-30b-a3b` | `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` @ `5a5a776300a41aaa681dd7ff0106608ef2bc90db` | `hermes` | `Qwen3` |

vLLM 0.34.0, `--max-model-len 32768`, `min_containers=0`, `max_containers=2`, `scaledown_window=300 s`, `timeout=3600 s`.
gpt-oss-20b is a reasoning model: reasoning is returned in `reasoning`/`reasoning_content`, so give it a generous `max_tokens`
(a 200-token cap can be consumed entirely by reasoning, leaving `content` empty).

## Deploy

```bash
uv venv -q -p 3.11 .venv && uv pip install -q --python .venv/bin/python modal openai
modal secret create capacitybench-vllm-key VLLM_API_KEY=$(openssl rand -hex 24)   # once; keep the key in .env (gitignored)
modal run modal_serving/vllm_app.py::prefetch     # once: pins weights into Volume capacitybench-hf-cache
modal deploy modal_serving/vllm_app.py
```

Endpoint URL pattern (the `/v1` suffix is the OpenAI base URL):

```
https://<workspace>--capacitybench-vllm-gptoss-serve.us-east.modal.run/v1
https://<workspace>--capacitybench-vllm-qwen3-serve.us-east.modal.run/v1
```

The URLs are public but vLLM rejects requests without `Authorization: Bearer <key>`; the key lives in Modal Secret
`capacitybench-vllm-key` (env `VLLM_API_KEY`). Cold start is about 3-4 min on first use (container start, load, compile),
so warm the endpoint before a run (`curl -H "Authorization: Bearer $KEY" $BASE/models`).

## Inspect

Inspect's `openai-api/<service>/<model>` provider reads `<SERVICE>_BASE_URL` and `<SERVICE>_API_KEY` (service name upper-cased, `-` to `_`).

```bash
export CBGPTOSS_BASE_URL=https://<workspace>--capacitybench-vllm-gptoss-serve.us-east.modal.run/v1
export CBGPTOSS_API_KEY=$CAPACITYBENCH_VLLM_API_KEY
export CBQWEN_BASE_URL=https://<workspace>--capacitybench-vllm-qwen3-serve.us-east.modal.run/v1
export CBQWEN_API_KEY=$CAPACITYBENCH_VLLM_API_KEY
```

`models.txt` lines:

```
openai-api/cbgptoss/gpt-oss-20b
openai-api/cbqwen/qwen3-30b-a3b
```

Suggested generation settings: `temperature=0.6`, `max_tokens=4096` or more for gpt-oss (reasoning); `max_connections` 8 or fewer per endpoint.

## Smoke test

```bash
CB_BASE_URL=<base>/v1 CB_API_KEY=$KEY python modal_serving/smoke.py <served-model-name>
```

## Stop

```bash
modal app stop capacitybench-vllm      # or scripts/modal_teardown.sh
```

## gpt-oss-120b (separate app `capacitybench-vllm-big`, added after the freeze)

`modal_serving/vllm_app_big.py`: `openai/gpt-oss-120b` @ `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`, one H100, vLLM 0.34.0,
`--max-model-len 32768 --gpu-memory-utilization 0.95 --max-num-batched-tokens 2048 --tool-call-parser openai --enable-auto-tool-choice`.
Deploy: `modal run modal_serving/vllm_app_big.py::prefetch` (about 18 min, once), then `modal deploy modal_serving/vllm_app_big.py`.
Stop: `modal app stop capacitybench-vllm-big`. Inspect: `openai-api/cbgptoss120/gpt-oss-120b` with
`CBGPTOSS120_BASE_URL` (`https://<workspace>--capacitybench-vllm-big-gptoss120-serve.us-east.modal.run/v1`) and `CBGPTOSS120_API_KEY`.
While the container is cold Modal answers 303; use a client that follows redirects.
