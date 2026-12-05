import json
from pathlib import Path

import pytest

from capacitybench.grade import TraceMismatchError, grade
from capacitybench.schema import TaskSpec
from website.export_demo import export_config, public_task, strict_json


@pytest.fixture
def sample():
    with open('data/tasks.jsonl') as f:
        return TaskSpec.model_validate_json(next(f))


def test_export_agrees_with_frozen_grader(sample):
    config = sample.oracle.config
    result = export_config(sample, config)
    assert result['grade'] == grade(sample, json.dumps({'config': config.model_dump()})).model_dump()
    assert len(result['heldout']) == 5


def test_public_metadata_has_no_hidden_inputs(sample):
    result = public_task(sample)
    assert set(result) == {'id', 'scenario', 'profile', 'traffic', 'targets', 'gpus'}
    assert 'seed' not in json.dumps(result)
    assert 'oracle' not in json.dumps(result)


def test_infinite_latency_is_strict_json():
    assert json.loads(strict_json({'p95_ms': float('inf')})) == {'p95_ms': None}


def test_hash_mismatch_refuses_export(sample):
    hashes = dict(sample.trace_sha256)
    hashes[sample.heldout_seeds[0]] = 'wrong'
    corrupt = sample.model_copy(update={'trace_sha256': hashes})
    with pytest.raises(TraceMismatchError):
        export_config(corrupt, sample.oracle.config)


def test_complete_artifact_contains_no_hidden_inputs():
    artifact = Path('website/public/demo-data.json')
    if not artifact.exists():
        pytest.skip('Run python -m website.export_demo to validate generated data')
    data = json.loads(artifact.read_text())
    forbidden = {'dev_seed', 'oracle_seeds', 'heldout_seeds', 'validation_seeds',
                 'trace_sha256', 'arrivals', 'oracle', 'oracle_config'}
    def check(value):
        if isinstance(value, dict):
            assert not (value.keys() & forbidden)
            for item in value.values():
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
    check(data)
    assert len(data['tasks']) == 6
    assert all(len(task['records']) == 144 for task in data['tasks'])
