import json
from pathlib import Path
import pandas as pd
import pytest
from llm_eval.evaluate import score,schedule
from llm_eval.metrics import summarize,paired_bootstrap
from llm_eval.report import report

def test_scoring():
    assert score('12.00',dict(kind='number',answer='12'))==('12',True)
    assert score('NaN',dict(kind='number',answer='12'))==(None,False)
    assert score(' {"b":2,"a":1}',dict(kind='json',answer='{"a":1,"b":2}'))[1]
    assert score('{"a":1,"a":2}',dict(kind='json',answer='{"a":2}'))==(None,False)
    assert score('  ADA ',dict(kind='text',answer='Ada'))==('ada',True)

def test_dataset():
    tasks=[json.loads(x) for x in Path('data/evaluation_tasks.jsonl').read_text().splitlines()]
    assert len(tasks)==len({t['id'] for t in tasks})==40
    assert all(score(t['answer'],t)[1] for t in tasks)
    assert len(schedule(tasks,['A','B'],3,42))==240
    assert schedule(tasks,['A','B'],3,42)==schedule(tasks,['A','B'],3,42)

@pytest.fixture
def rows():
    return [dict(task_id=t,category='fixture',model=m,trial=r,correct=m=='B',success=True,normalized=m,latency_s=1.) for t in ['1','2'] for m in ['A','B'] for r in [1,2,3]]

def test_metrics(rows):
    df=pd.DataFrame(rows); s=summarize(df)
    assert list(s.accuracy)==[0,1] and list(s.consistency)==[1,1]
    assert paired_bootstrap(df)['lower']==1

def test_report(tmp_path,rows):
    (tmp_path/'manifest.json').write_text(json.dumps(dict(mode='test fixture, not model outputs',task_ids=['1','2'],models=['A','B'],repeats=3)))
    (tmp_path/'responses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    report(tmp_path)
    assert (tmp_path/'figures/accuracy.png').stat().st_size>0
    assert (tmp_path/'summary.csv').exists()
    (tmp_path/'responses.jsonl').write_text(json.dumps(rows[0])+'\n')
    with pytest.raises(ValueError): report(tmp_path)

def test_free_plan_guard(monkeypatch,tmp_path):
    from llm_eval.cli import run
    from llm_eval import cli
    monkeypatch.delenv('GEMINI_API_KEY',raising=False)
    monkeypatch.setattr(cli,'available_models',lambda *args: pytest.fail('Unexpected network call'))
    with pytest.raises(SystemExit): run('config.yaml',tmp_path,True)
    monkeypatch.setenv('GEMINI_API_KEY','test-only')
    with pytest.raises(SystemExit): run('config.yaml',tmp_path,False)

def test_resume_and_quota_stop(monkeypatch,tmp_path):
    import yaml
    from urllib.error import HTTPError
    from llm_eval import cli
    cfg=yaml.safe_load(Path('config.yaml').read_text())
    dataset=tmp_path/'data.jsonl'; dataset.write_text(Path(cfg['dataset']).read_text().splitlines()[0]+'\n')
    cfg['dataset']=str(dataset); config=tmp_path/'config.yaml'; config.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv('GEMINI_API_KEY','test-only')
    monkeypatch.setattr(cli,'available_models',lambda: set(cfg['models']))
    monkeypatch.setattr(cli.time,'sleep',lambda seconds: None)
    calls=[]
    def complete(model,prompt,config):
        calls.append(model)
        if len(calls)==2: raise HTTPError('https://generativelanguage.googleapis.com',429,'quota',{},None)
        return dict(response='888',latency_s=1.,finish_reason='stop',usage={},cost_usd=None)
    monkeypatch.setattr(cli,'complete',complete)
    out=tmp_path/'run'
    with pytest.raises(SystemExit): cli.run(config,out,True)
    assert len((out/'responses.jsonl').read_text().splitlines())==1
    cli.run(config,out,True)
    assert len((out/'responses.jsonl').read_text().splitlines())==6
    assert len(calls)==7
    saved=list(map(json.loads,(out/'responses.jsonl').read_text().splitlines()))
    assert all(r['started_at'] and r['finished_at'] for r in saved)
    cli.run(config,out,True)
    assert len(calls)==7

def test_gemini_response(monkeypatch):
    from llm_eval import models
    def fake(path, payload):
        assert path == 'models/test:generateContent'
        assert payload['generationConfig']['maxOutputTokens'] == 512
        return {'candidates':[{'content':{'parts':[{'text':'hidden','thought':True},{'text':'42'}]},'finishReason':'STOP'}], 'usageMetadata':{'totalTokenCount':12},'modelVersion':'test-v1'}
    monkeypatch.setattr(models,'request',fake)
    result=models.complete('test','question',{'temperature':0.2,'max_completion_tokens':512})
    assert result['response']=='42' and result['finish_reason']=='stop' and result['usage']['totalTokenCount']==12
