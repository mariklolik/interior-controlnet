import json
import time
import numpy as np
from scripts.xl.jobs import requests,submit,finish,queue
from scripts.xl.inputs import home,system,read
from scripts.editor.data import sha


def average(rows,key,missing=0.):
    values=[float(r[key]) for r in rows if r.get(key) is not None]
    return float(np.mean(values)) if values else missing


def checkpoint_rank(rows):
    d=average(rows,'absrel',10)
    return (int(d<=.10),average(rows,'success'),average(rows,'furnished'),-d)


def grid_rank(rows):
    return (min(average([r for r in rows if r['mode']==m],'furnished') for m in 'BCD'),
            average(rows,'bf1'),-average(rows,'absrel',10))


def folds(rows):
    return {r['house_id']:i%5 for i,r in enumerate(rows)}


def write(path,d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2))
    tmp.replace(path)


def score(model,name):
    out=queue/name/'metrics'
    if (out/'rows.csv').exists():
        return read(out/'rows.jsonl')
    tasks=finish(name)
    return model.run(tasks,out)


def check(model,tune):
    train=system/'training/main'
    history=[]
    stops=0
    base=score(model,'baseline')
    print('base',checkpoint_rank(base),flush=True)
    for k in range(1,7):
        ready=train/f'check-{k}.ready.json'
        while not ready.exists():
            time.sleep(2)
        ck=f'models/xl01/main/check-{k}.safetensors'
        assert sha(ck)==json.loads(ready.read_text())['sha256']
        items=[]
        for scale in [.5,1.]:
            tag=f'check{k}_{scale}'
            if not (queue/tag/'tasks.jsonl').exists():
                submit(tag,requests(tune[:12],'tune/'+tag,['A'],1,ck,scale))
            items.append((tag,scale))
        previous=max((r['rank'] for r in history),default=None)
        for tag,scale in items:
            rows=score(model,tag)
            history.append(dict(tag=tag,k=k,checkpoint=ck,scale=scale,rank=checkpoint_rank(rows),
                                bf1=average(rows,'bf1'),quality=average(rows,'quality')))
            print(tag,history[-1]['rank'],flush=True)
        worse=previous is not None and max(r['rank'] for r in history[-2:])<previous
        write(system/'epochs.json',history)
        write(train/f'check-{k}.decision.json',dict(deteriorated=worse))
        stops=stops+1 if worse else 0
        if stops==2:
            break
    best=max(history,key=lambda r:r['rank'])
    write(system/'best.json',best)
    return best


def tune_maps(model,tune,best):
    ck,scale=best['checkpoint'],best['scale']
    rows=tune[12:32]
    tags={}
    for weight in (.2,.4):
        for start in (0.,.6):
            tag=f'grid{weight}_{start}'
            tags[tag]=dict(weight=weight,start=start)
            if not (queue/tag/'tasks.jsonl').exists():
                submit(tag,requests(rows,'tune/'+tag,['B','C','D'],1,ck,scale,weight,start))
    if not (queue/'mapchange/tasks.jsonl').exists():
        submit('mapchange',requests(rows[:4],'tune/mapchange',['B','C'],1,ck,scale,.2,0.,True))
    sets={tag:score(model,tag) for tag in tags}
    mapping=folds(rows)
    def rank(tag,i):
        return grid_rank([r for r in sets[tag] if mapping[r['house_id']]!=i])
    cv=[]
    for i in range(5):
        chosen=max(tags,key=lambda k:rank(k,i))
        held=[r for r in sets[chosen] if mapping[r['house_id']]==i]
        cv.append(dict(fold=i,chosen=chosen,score=grid_rank(held)))
    score(model,'mapchange')
    winner=max(tags,key=lambda k:rank(k,None))
    write(system/'grid.json',dict(folds=mapping,heldout=cv,scores={t:rank(t,None) for t in tags},
                                  winner=winner,**tags[winner]))


if __name__=='__main__':
    from scripts.metrics.xl import Evaluator
    evaluator=Evaluator()
    tuning=read(home/'tune_plans.jsonl')
    best=check(evaluator,tuning)
    tune_maps(evaluator,tuning,best)
