import pytest
import pandas as pd
from scripts.publication.export import allowed


def test_restricted():
    for value in ['real','private','https://outside/','/home/user','../hidden']:
        with pytest.raises(ValueError):
            allowed(pd.DataFrame([{'split':'test','path':value}]))
    allowed(pd.DataFrame([{'split':'test','path':'reports/xl01/test/generated.png'}]))


def test_refusal_strata():
    from scripts.publication.export import attach
    df=pd.DataFrame([dict(id='x',status='refusal'),dict(id='y',status='ok',has_window=1)])
    out=attach(df,{'x':dict(has_window=0),'y':dict(has_window=1)})
    assert list(out.has_window)==[0,1]


def test_examples():
    from scripts.publication.gallery import choices
    rows=[dict(house_id=str(i),repeat=r,mode='A',status='ok',success=int(i>0),bf1=.2*i)
          for r in range(4) for i in range(5)]
    result=choices(pd.DataFrame(rows))
    assert result['failure']=='0' and result['typical']=='2'
