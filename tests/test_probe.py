import json

from capacitybench.schema import Config


def test_handwritten_modal_defaults(tiny_task):
    from probe.freeform import extract_reply

    reply = """
import modal

app = modal.App("embed")
@app.function(gpu="HAND")
@modal.batched(max_batch_size=16, wait_ms=20)
def serve(items):
    return items
"""
    result = extract_reply(reply, tiny_task)
    assert result.status == "ok"
    assert result.config == Config(
        gpu="HAND", max_batch_size=16, wait_ms=20,
        min_containers=0, buffer_containers=0, max_containers=64,
        scaledown_window_s=60,
    )


def test_handwritten_modal_knobs(tiny_task):
    from probe.freeform import extract_reply

    reply = """
app = modal.App("embed")
@app.function(gpu="HAND", min_containers=1, buffer_containers=2,
              max_containers=8, scaledown_window=180)
@modal.batched(max_batch_size=4, wait_ms=50)
def serve(items):
    return items
"""
    result = extract_reply(reply, tiny_task)
    assert result.status == "ok"
    assert result.config.gpu == "HAND"
    assert result.config.max_batch_size == 4
    assert result.config.wait_ms == 50
    assert result.config.min_containers == 1
    assert result.config.buffer_containers == 2
    assert result.config.max_containers == 8
    assert result.config.scaledown_window_s == 180


def test_concurrent_is_unsupported(tiny_task):
    from probe.freeform import extract_reply

    reply = """
@app.function(gpu="HAND")
@modal.concurrent(max_inputs=10)
@modal.batched(max_batch_size=16, wait_ms=20)
def serve(items):
    return items
"""
    result = extract_reply(reply, tiny_task)
    assert "modal.concurrent" in result.unsupported
    assert result.status == "ok"


def test_no_modal_app_is_no_config(tiny_task):
    from probe.freeform import extract_reply

    result = extract_reply("I would use a queue and autoscaling.", tiny_task)
    assert result.status == "no config"
    assert result.config is None


def test_off_menu_gpu_is_excluded(tiny_task):
    from probe.freeform import extract_reply

    reply = '@app.function(gpu="H100", min_containers=1)\n@modal.batched(max_batch_size=16, wait_ms=20)'
    result = extract_reply(reply, tiny_task)
    assert result.status == "off-menu"
    assert result.config is None


def test_batch_above_latency_table_is_off_table(tiny_task):
    from probe.freeform import extract_reply

    reply = '@app.function(gpu="HAND", min_containers=1)\n@modal.batched(max_batch_size=64, wait_ms=20)'
    result = extract_reply(reply, tiny_task)
    assert result.status == "off-table"
    assert result.config is None


def test_load_raw_accepts_probe_line_formats(tmp_path):
    from probe.freeform import load_raw

    path = tmp_path / "probe_raw.jsonl"
    path.write_text("\n".join([
        json.dumps({"task_id": "tiny-steady", "model": "model-a", "reply": "one"}),
        json.dumps({"task_id": "tiny-steady", "model": "model-b", "raw": "two"}),
    ]))
    rows = load_raw(path)
    assert rows[0]["reply"] == "one"
    assert rows[1]["reply"] == "two"
