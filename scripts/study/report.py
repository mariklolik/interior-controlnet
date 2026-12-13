import numpy as np
import pandas as pd

contrasts={'B-A':[-1,1,0,0],'C-A':[-1,0,1,0],'D-A':[-1,0,0,1],
           'D-B':[0,-1,0,1],'D-C':[0,0,-1,1],'D-B-C+A':[1,-1,-1,1]}


def paired(frame,metrics):
    rng=np.random.default_rng(20261213)
    rows=[]
    for metric in metrics:
        wide=frame.pivot(index=['house_id','id','seed'],columns='mode',values=metric)
        common=wide.reindex(columns=list('ABCD')).dropna().astype(float)
        houses=common.groupby(level='house_id').mean()
        n=len(houses)
        if not n:
            continue
        indices=rng.integers(n,size=(5000,n))
        for name,coef in contrasts.items():
            delta=houses.to_numpy() @ coef
            lo,hi=np.quantile(delta[indices].mean(1),[.025,.975])
            rows.append(dict(metric=metric,contrast=name,delta=delta.mean(),low=lo,high=hi,
                             houses=n,quartets=len(common),total=len(wide)))
    return pd.DataFrame(rows)


def summarize(frame, metrics):
    means=frame.groupby(['house_id','mode'])[metrics].mean()
    return means.groupby('mode').mean().join(means.groupby('mode').count().add_suffix('_houses'))
