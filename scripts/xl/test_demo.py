from pathlib import Path
from scripts.xl.demo import request
from scripts.xl.inputs import home,read


def test_demo():
    plan=next(r for r in read(home/'preview_plans.jsonl') if not r['reason'])
    cfg=dict(checkpoint='adapter',scale=.5,weight=.2,start=.6)
    d=request(plan,'D',17,cfg)
    assert d['depth']==plan['depth'] and d['canny']==plan['canny']
    assert request(plan,'A0',17,cfg)['checkpoint'] is None
    assert request(plan,'A',17,cfg)['depth'] is None
    assert {'y','geometry','instances_y','layout_x'}.isdisjoint(d)
