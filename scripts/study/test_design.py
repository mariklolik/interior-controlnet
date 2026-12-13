from design import partition, select
from report import paired
import pandas as pd


def test_partition():
    rows=[dict(id=f'{i}_{j}',house_id=str(i),room_type=str(i%4)) for i in range(100) for j in range(3)]
    train,cal=partition(rows)
    assert len(cal)==120 and len(train)==180
    assert not {r['house_id'] for r in train}&{r['house_id'] for r in cal}
    assert partition(rows[::-1])[1]==cal
    sample=select(rows,12)
    assert len({r['house_id'] for r in sample})==12
    assert len({r['room_type'] for r in sample})==4


def test_paired():
    frame=pd.DataFrame([dict(house_id=h, id=k, seed=17, mode=m, v=(m=='D')*h) for h,k in [(1,1),(1,2),(3,3)] for m in 'ABCD'])
    result=paired(frame,['v'])
    assert result.query('contrast=="D-A"').iloc[0]['delta']==2
    assert result.query('contrast=="D-B-C+A"').iloc[0]['delta']==2
