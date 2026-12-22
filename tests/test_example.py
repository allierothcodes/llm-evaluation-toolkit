"""Offline regression test against the real, immutable benchmark."""
import hashlib
import shutil
from pathlib import Path

import pytest

from llm_eval.audit import analyze, audited_rows
from llm_eval.report import report


def test_published_example_reproduces(tmp_path):
    source = Path('results/example')
    raw = source / 'responses.jsonl'
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == (
        'ec2a37bd124772e148c21b8fbc106a39d8755ee6dfe5bb160ce94b2eb63bf655')
    for name in ('manifest.json', 'responses.jsonl'):
        shutil.copyfile(source / name, tmp_path / name)
    assert len(audited_rows(tmp_path, 'data/evaluation_tasks.jsonl')) == 240
    report(tmp_path)
    result = analyze(tmp_path).set_index('model')
    for model, expected in [('gemini-3.1-flash-lite', (82, 97, 103)),
                            ('gemini-3.5-flash-lite', (82, 100, 113))]:
        row = result.loc[model]
        assert tuple(row[k] for k in ['strict_correct','relaxed_correct',
                                     'successful_requests']) == expected
        assert row.strict_accuracy == pytest.approx(82/120)
    assert (tmp_path/'figures/latency.png').stat().st_size > 0
    assert (tmp_path/'analysis/sensitivity.png').stat().st_size > 0
