import pandas as pd
from scripts.publication.delivery import rank


def test_rejects_better_seed_and_bad_shape():
    base=dict(status='ok',success=1,pass_visual=1,bf1=.93,repeat=0,detail='yes',shadow='yes')
    df=pd.DataFrame([base,base|dict(repeat=1,bf1=1.),base|dict(pass_visual=0,bf1=1.)])
    assert rank(df).index.tolist()==[0]
