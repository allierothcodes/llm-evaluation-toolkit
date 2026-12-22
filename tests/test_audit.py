import hashlib
import json
from pathlib import Path

import pytest

from llm_eval.audit import analyze, audited_rows, relaxed_score
from llm_eval.evaluate import score


def test_relaxed_rules():
    task = dict(kind='json', answer='{"a":1}')
    assert relaxed_score('\x60\x60\x60json\n{"a":1}\n\x60\x60\x60', task)[1]
    assert not relaxed_score('Here it is:\n\x60\x60\x60json\n{"a":1}\n\x60\x60\x60', task)[1]
    assert not relaxed_score('\x60\x60\x60json\n{"a":1,"a":1}\n\x60\x60\x60', task)[1]
    assert not relaxed_score('\x60\x60\x60json\n{"a":2}\n\x60\x60\x60', task)[1]
    assert relaxed_score('No.', dict(kind='text', answer='no'))[1]
    assert not relaxed_score('No.', dict(kind='text', answer='yes'))[1]
    assert not relaxed_score('Ada.', dict(kind='text', answer='Ada'))[1]
    assert not relaxed_score('Answer: 42', dict(kind='number', answer='42'))[1]


@pytest.fixture
def example(tmp_path):
    dataset = tmp_path / 'dataset.jsonl'
    tasks = [dict(id='t1', category='logic', kind='text', answer='yes'),
             dict(id='t2', category='structured', kind='json', answer='{"a":1}')]
    dataset.write_text(''.join(json.dumps(t)+'\n' for t in tasks))
    manifest = dict(task_ids=['t1','t2'], models=['A','B'], repeats=2,
                    dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest())
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    rows = []
    for t in tasks:
        for model in manifest['models']:
            for trial in (1,2):
                response = t['answer']
                if model=='B' and t['id']=='t1':
                    response = 'Yes.'
                if model=='B' and t['id']=='t2':
                    response = '\x60\x60\x60json\n{"a":1}\n\x60\x60\x60'
                success = not (model=='A' and t['id']=='t1' and trial==1)
                n,c = score(response,t) if success else (None,False)
                rows.append(dict(task_id=t['id'],category=t['category'],model=model,trial=trial,
                                 response=response if success else '',success=success,
                                 finish_reason='stop' if success else None,normalized=n,correct=c,
                                 usage={'totalTokenCount':10} if success else None,
                                 error=None if success else 'HTTP 503'))
    (tmp_path/'responses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return tmp_path,dataset


def test_analysis_preserves_source(example):
    directory,dataset=example
    source=directory/'responses.jsonl'
    before=source.read_bytes()
    result=analyze(directory,dataset).set_index('model')
    assert result.loc['A','strict_accuracy']==.75
    assert result.loc['A','strict_conditional_accuracy']==1
    assert result.loc['B','strict_accuracy']==0
    assert result.loc['B','relaxed_accuracy']==1
    assert result.loc['B','recovered_answers']==4
    assert result.loc['B','json_format_compliance']==0
    assert result.loc['A','reported_tokens']==30
    assert (directory/'analysis/sensitivity.png').stat().st_size>0
    assert (directory/'analysis/errors.csv').read_text().splitlines()[-1]=='A,HTTP 503,1'
    assert source.read_bytes()==before


def test_dataset_hash_rejection(example):
    directory,dataset=example
    dataset.write_text(dataset.read_text()+'\n')
    with pytest.raises(ValueError, match='SHA-256'):
        audited_rows(directory,dataset)


def test_score_tampering_rejected(example):
    directory,dataset=example
    source=directory/'responses.jsonl'
    rows=list(map(json.loads,source.read_text().splitlines()))
    rows[0]['correct']=True
    source.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError, match='strict score mismatch'):
        audited_rows(directory,dataset)


def test_duplicate_trial_rejected(example):
    directory,dataset=example
    source=directory/'responses.jsonl'
    source.write_text(source.read_text()+source.read_text().splitlines()[0]+'\n')
    with pytest.raises(ValueError, match='duplicate'):
        audited_rows(directory,dataset)
