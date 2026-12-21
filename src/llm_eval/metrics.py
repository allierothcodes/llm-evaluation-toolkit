"""Question-level paired bootstrap; failures count as incorrect."""
import numpy as np
import pandas as pd

def summarize(df):
    rows=[]
    for model, g in df.groupby('model', sort=True):
        ok=g[g.success]
        consistency=g.groupby('task_id')[['success','normalized']].apply(lambda x: bool(x.success.all() and x.normalized.notna().all() and x.normalized.nunique()==1))
        rows.append(dict(model=model, requests=len(g), accuracy=g.correct.mean(), reliability=g.success.mean(),
            valid_response_rate=g.normalized.notna().mean(), consistency=consistency.mean(),
            median_latency_s=ok.latency_s.median(), p95_latency_s=ok.latency_s.quantile(.95)))
    return pd.DataFrame(rows)

def paired_bootstrap(df, seed=42, draws=10000):
    table=df.groupby(['task_id','model']).correct.mean().unstack()
    if table.shape[1]!=2 or table.isna().any().any():
        raise ValueError('two complete paired models required')
    differences=(table.iloc[:,1]-table.iloc[:,0]).to_numpy()
    samples=np.random.default_rng(seed).choice(differences,(draws,len(differences)),replace=True).mean(axis=1)
    return dict(model_a=table.columns[0],model_b=table.columns[1],difference=float(differences.mean()),
                lower=float(np.quantile(samples,.025)),upper=float(np.quantile(samples,.975)))
