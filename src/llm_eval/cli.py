import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
import yaml
from .evaluate import schedule, score
from .models import complete, available_models
from .report import report

def run(config_path, output, confirm_free=False):
    cfg=yaml.safe_load(Path(config_path).read_text()); output=Path(output)
    if not confirm_free or not os.getenv('GEMINI_API_KEY'):
        raise SystemExit('Set GEMINI_API_KEY and confirm your account is Free Plan with --confirm-free-plan.')
    raw=Path(cfg['dataset']).read_bytes(); tasks=[json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(set(t['id'] for t in tasks))!=len(tasks) or not tasks or len(set(cfg['models']))!=2 or len(cfg['models'])!=2 or not 2<=cfg['repeats']<=3 or len(tasks)>50:
        raise ValueError('Expected unique tasks, two models, 2–3 trials, at most 50 tasks.')
    if cfg['interval_seconds']<8 or not 1<=cfg['max_completion_tokens']<=512:
        raise ValueError('Safety bounds: interval >=8 seconds, output <=512 tokens.')
    available=available_models()
    if not set(cfg['models'])<=available:
        raise SystemExit('Configured models not available to this account.')
    output.mkdir(parents=True,exist_ok=True); manifest_path=output/'manifest.json'; records=output/'responses.jsonl'
    manifest=dict(mode='live',provider='gemini',models=cfg['models'],task_ids=[t['id'] for t in tasks],repeats=cfg['repeats'],config=cfg,dataset_sha256=hashlib.sha256(raw).hexdigest())
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=manifest:
        raise ValueError('Cannot resume with changed configuration or data.')
    if records.exists() and not manifest_path.exists():
        raise ValueError('Missing manifest.')
    manifest_path.write_text(json.dumps(manifest,indent=2))
    done={(r['task_id'],r['model'],r['trial']) for r in map(json.loads,records.read_text().splitlines())} if records.exists() else set()
    with records.open('a') as f:
        for task,model,trial in schedule(tasks,cfg['models'],cfg['repeats'],cfg['seed']):
            if (task['id'],model,trial) in done: continue
            try:
                result=complete(model,task['prompt'],cfg)
            except HTTPError as exc:
                if exc.code in (400,401,402,403,404,429):
                    raise SystemExit(f'API stopped with HTTP {exc.code}; check account limits and resume.') from None
                result=dict(response='',latency_s=None,error=f'HTTP {exc.code}',cost_usd=None)
            except (URLError, TimeoutError):
                result=dict(response='',latency_s=None,error='transport error',cost_usd=None)
            normalized,correct=score(result['response'],task)
            success='error' not in result
            if not success or result.get('finish_reason')!='stop': normalized,correct=None,False
            row=dict(task_id=task['id'],category=task['category'],model=model,trial=trial,success=success,correct=correct,normalized=normalized,**result)
            f.write(json.dumps(row)+'\n'); f.flush(); time.sleep(cfg['interval_seconds'])

def main():
    parser=argparse.ArgumentParser(); sub=parser.add_subparsers(dest='command',required=True)
    r=sub.add_parser('run'); r.add_argument('--config',default='config.yaml'); r.add_argument('--output',default='results/live'); r.add_argument('--confirm-free-plan',action='store_true')
    p=sub.add_parser('report'); p.add_argument('--results',default='results/live')
    args=parser.parse_args()
    if args.command=='run': run(args.config,args.output,args.confirm_free_plan)
    else: report(args.results)
if __name__=='__main__': main()
