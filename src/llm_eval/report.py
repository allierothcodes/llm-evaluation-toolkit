import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from .metrics import summarize, paired_bootstrap

def report(directory):
    directory=Path(directory)
    manifest=json.loads((directory/'manifest.json').read_text())
    df=pd.read_json(directory/'responses.jsonl',lines=True,convert_dates=False,dtype={'task_id':str,'model':str,'normalized':str})
    expected={(t,m,r) for t in manifest['task_ids'] for m in manifest['models'] for r in range(1,manifest['repeats']+1)}
    actual=set(zip(df.task_id,df.model,df.trial))
    if actual!=expected or len(df)!=len(expected):
        raise ValueError('Incomplete or duplicate trial records; resume first.')
    summary=summarize(df)
    summary.to_csv(directory/'summary.csv',index=False)
    ci=paired_bootstrap(df)
    (directory/'paired_accuracy.json').write_text(json.dumps(ci,indent=2))
    figures=directory/'figures'; figures.mkdir(exist_ok=True)
    def save(name):
        plt.tight_layout(); plt.savefig(figures/name,dpi=160); plt.close()
    df.groupby(['category','model']).correct.mean().unstack().plot.bar(rot=20,ylim=(0,1),ylabel='Accuracy',title='Accuracy by task category'); save('accuracy.png')
    summary.set_index('model')[['accuracy','consistency','reliability']].plot.bar(rot=10,ylim=(0,1),title='Performance and reliability'); save('reliability.png')
    ok=df[df.success]
    if not ok.empty:
        ok.boxplot(column='latency_s',by='model',rot=10); plt.suptitle(''); plt.title('Successful request latency'); plt.ylabel('Seconds'); save('latency.png')
    plt.figure(); plt.hlines(0,ci['lower'],ci['upper']); plt.scatter(ci['difference'],0); plt.axvline(0,linestyle='--'); plt.yticks([]); plt.xlabel('Accuracy difference (B minus A)'); plt.title('Paired question bootstrap: 95% interval'); save('paired_difference.png')
    (directory/'report.md').write_text(f"# Evaluation report\n\nMode: **{manifest['mode']}**.\n\n````\n{summary.to_string(index=False)}\n````\n\nPaired accuracy difference ({ci['model_b']} minus {ci['model_a']}): {ci['difference']:.1%}, 95% interval [{ci['lower']:.1%}, {ci['upper']:.1%}].\n\nSynthetic tasks are not representative of all model capabilities. Latency includes network time; costs are not independently verified.\n")
