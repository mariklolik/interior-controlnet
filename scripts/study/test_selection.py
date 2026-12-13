import pandas as pd
import pytest
from selection import winner
from blind import ratings


def test_winner():
    df=pd.DataFrame({'furnished':[.8,.7,.85],'bf1':[.4,.8,.2],'absrel':[.2,.1,.3]})
    assert winner(df)==2
    df.furnished=[.95,.93,1.]
    assert winner(df)==1
    df.bf1=[.8,.8,.8]
    assert winner(df)==1


def test_import():
    key=pd.DataFrame(dict(token=list('1234'),mode=list('ABCD'),id='x',house_id='h',seed=17,split='test'))
    answers=pd.DataFrame(dict(token=list('1234'),realism=[4,5,4,5],instruction=[1,1,1,0]))
    assert len(ratings(key,answers))==4
    with pytest.raises(ValueError):
        ratings(key,answers.iloc[:3])
    with pytest.raises(ValueError):
        ratings(key,answers.assign(realism=6))
