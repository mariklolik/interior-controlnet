import pandas as pd
import pytest
from scripts.publication.stats import estimates,check


def test_paired():
    frame=pd.DataFrame([dict(house_id=g,mode=m,repeat=k,success=int(m=='D' and g==1))
                        for g in [1,2] for k in range(g) for m in ['A0','A','B','C','D']])
    rows=estimates(frame,['success'])
    assert rows.query("contrast=='D-A'").iloc[0].delta==.5
    with pytest.raises(ValueError):
        check(frame,2,'test')
