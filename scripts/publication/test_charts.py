import pandas as pd
from scripts.publication.charts import deltas


def test_delta_points():
    rows=pd.DataFrame([dict(metric=k,contrast=c,delta=.035,low=.01,high=.1)
                       for k in ('bf1','furnished') for c in ('B-A','C-A','D-A','A-A0')])
    assert abs(deltas(rows,'furnished').iloc[0].delta-3.5)<1e-6
    assert deltas(rows,'bf1').iloc[0].delta==.035
