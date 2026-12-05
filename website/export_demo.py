"""Export a presentation dataset using the frozen simulator, never an approximation."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from capacitybench.grade import evaluate, grade
from capacitybench.schema import Config, TaskSpec
from capacitybench.sim import meets

ROOT = Path(__file__).resolve().parents[1]
POLICIES = {
    'lean': dict(wait_ms=0, buffer_containers=0, max_containers=4, scaledown_window_s=10),
    'buffered': dict(wait_ms=20, buffer_containers=1, max_containers=8, scaledown_window_s=60),
    'patient': dict(wait_ms=50, buffer_containers=2, max_containers=16, scaledown_window_s=180),
}


def strict_json(value):
    def clean(v):
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v
    return json.dumps(clean(value), allow_nan=False, separators=(',', ':'))


def public_task(task):
    return dict(id=task.task_id, scenario=task.scenario, profile=task.profile,
                traffic=task.traffic.model_dump(), targets=task.targets.model_dump(),
                gpus={k: v.model_dump() for k, v in task.gpus.items()})


def export_config(task, config):
    scored = grade(task, json.dumps({'config': config.model_dump()}))
    dev = evaluate(task, config, [task.dev_seed])[0]
    held = evaluate(task, config, task.heldout_seeds)
    return dict(config=config.model_dump(), grade=scored.model_dump(),
                dev={**dev.model_dump(), 'targets_met': meets(task, dev)},
                heldout=[{**r.model_dump(), 'targets_met': meets(task, r)} for r in held])


def export_task(raw):
    task = TaskSpec.model_validate_json(raw)
    records = {}
    for gpu, batch, warm, policy in itertools.product(task.space.gpus, [1, 4, 16, 32], [0, 1, 2, 4], POLICIES):
        config = Config(gpu=gpu, max_batch_size=batch, min_containers=warm, **POLICIES[policy])
        if task.space.validate_config(config, task.gpus) is not None:
            raise ValueError('Demo setting outside frozen grid')
        records[f'{gpu}|{batch}|{warm}|{policy}'] = export_config(task, config)
    print(f'Exported {task.task_id}: {len(records)} configurations', flush=True)
    return {**public_task(task), 'records': records,
            'reference_cost': task.oracle.heldout_cost_usd}


def main():
    task_file = ROOT / 'data/tasks.jsonl'
    selected = [line for line in task_file.read_text().splitlines() if '-t0.8-' in json.loads(line)['task_id']]
    if len(selected) != 6:
        raise ValueError('Expected six pilot tasks')
    with ProcessPoolExecutor(max_workers=4) as pool:
        tasks = list(pool.map(export_task, selected))
    with (ROOT / 'results/summary.csv').open() as f:
        rows = [{k: (v if k in ('model', 'mode') else float(v)) for k, v in row.items()} for row in csv.DictReader(f)]
    output = dict(tasks=tasks, policies=POLICIES, results=rows,
                  provenance={'tasks_sha256': hashlib.sha256(task_file.read_bytes()).hexdigest(),
                              'freeze': 'frozen-v1', 'demo_configs_per_task': 144,
                              'results_source': 'results/summary.csv'})
    dest = ROOT / 'website/public/demo-data.json'
    dest.write_text(strict_json(output))
    print(f'Wrote {dest} ({dest.stat().st_size:,} bytes)', flush=True)


if __name__ == '__main__':
    main()
