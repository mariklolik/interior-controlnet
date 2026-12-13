from scripts.xl.jobs import requests, batch_groups
from scripts.xl.inputs import home,read,seed


def test_matched():
    rows=read(home/'preview_plans.jsonl')[:5]
    jobs=requests(rows,'preview',['A0','A','B','C','D'],4,'model',.5,.4,.6)
    assert len(jobs)==100
    assert {r['seed'] for r in jobs if r['id']==rows[0]['id']}=={seed(rows[0]['house_id'],rows[0]['view'],i) for i in range(4)}
    assert len(set(r['output'] for r in jobs))==100
    for b in batch_groups(jobs):
        assert len(b)<=4 and len({j['mode'] for j in b})==1
    assert not set(jobs[0])&{'geometry','y','mask_y','depth_x'}



def test_stream():
    rows=read(home/'preview_plans.jsonl')[:3]
    b=list(batch_groups(requests(rows,'compare',['A','B','C','D'],4,'model')))
    assert [g[0]['mode'] for g in b[:4]]==list('ABCD')
    assert len({j['id'] for g in b[:4] for j in g})==1
