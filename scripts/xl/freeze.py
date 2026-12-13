import json
from pathlib import Path
import hmac
import re
import sys
import yaml

from scripts.xl.inputs import home,run,system,read,store,blind,digest
from scripts.xl.jobs import requests,submit
from scripts.editor.data import sha


def private_sample(items):
    pool=sorted(items,key=lambda r:digest('transfer-xl-'+r['id']))
    chosen={}
    for n,test in [(8,lambda r:r['door']),(16,lambda r:r['multi']),
                   (22,lambda r:r['size'][1]>r['size'][0]),(30,lambda r:True)]:
        for r in pool:
            if len(chosen)>=n:
                break
            if test(r):
                chosen.setdefault(r['group'],r)
    return list(chosen.values())


def private_index(source):
    meta=source/'_system'
    inputs=json.loads((meta/'registry_final.json').read_text())
    salt=(meta/'key').read_bytes()
    pool=[]
    for r in inputs:
        if r['final']=='accept':
            obj=r['result']
            group=hmac.digest(salt,str(r['source']['item_id']).encode(),'sha256').hex()[:32]
            pool.append(dict(id=r['sample_id'],size=r['size'],group=group,door=obj['doorway']=='yes',
                             multi=bool(re.search('два окна|несколько окон|окна|оконные',obj['evidence'].lower())),
                             checksum=r['input_sha256']))
    rows=[]
    for r in private_sample(pool):
        x=source/'images'/(r['id']+'.png')
        assert sha(x)==r['checksum']
        rows.append(dict(id=r['id'],house_id=r['group'],room_type='LivingRoom',view=0,x=str(x)))
    assert len(rows)==30
    store(system/'private_source.jsonl',private_sample(pool))
    store(home/'real.jsonl',rows)


def freeze():
    best,grid=[json.loads((system/f'{k}.json').read_text()) for k in ('best','grid')]
    ck=best['checkpoint']
    hashes={str(p):sha(p) for key in ['xl','metrics'] for p in Path('scripts',key).glob('*.py')}
    config=yaml.safe_load((system/'protocol.yaml').read_text())
    assert all(sha(p)==v for p,v in config['frozen'].items())
    assert sha(system/'protocol.yaml')==(system/'protocol.sha256').read_text().split()[0]
    spec=dict(checkpoint=ck,scale=best['scale'],weight=grid['weight'],start=grid['start'])
    tasks=requests(read(home/'compare_plans.jsonl'),'compare',['A','B','C','D'],4,**spec)
    records=read(home/'test.jsonl')
    store(home/'unseen.jsonl',[blind(r,home) for r in records])
    schedule=[]
    from scripts.xl.inputs import seed
    for r in records:
        for i in range(4):
            for m in ['A0','A','B','C','D']:
                schedule.append(dict(id=r['id'],mode=m,repeat=i,seed=seed(r['house_id'],r['view'],i)))
    assert len(schedule)==2000
    store(system/'schedule.jsonl',schedule)
    doc=dict(protocol=sha(system/'protocol.yaml'),code=hashes,weights=sha(ck),editor=spec,
             settings=config['settings'],test=sha(home/'test.jsonl'),schedule=sha(system/'schedule.jsonl'),
             unseen=sha(home/'unseen.jsonl'),compare=sha(home/'compare_plans.jsonl'))
    path=system/'final_config.yaml'
    content=yaml.safe_dump(doc,sort_keys=False)
    if path.exists():
        assert path.read_text()==content
    path.write_text(content)
    path.with_suffix('.sha256').write_text(sha(path)+'  '+str(path)+'\n')
    print(sha(path),spec)
    submit('compare',tasks)


def launch(part):
    config=yaml.safe_load((system/'final_config.yaml').read_text())
    assert sha(config['editor']['checkpoint'])==config['weights']
    assert all(sha(p)==v for p,v in config['code'].items())
    src='unseen' if part=='test' else part
    plans=read(home/(src+'_plans.jsonl'))
    jobs=requests(plans,part,['A0','A','B','C','D'],4,**config['editor'])
    if part=='test':
        assert sha(home/'unseen.jsonl')==config['unseen']
        key=lambda r:(r['id'],r['repeat'],r['seed'],r['mode'])
        assert sorted(map(key,jobs))==sorted(map(key,read(system/'schedule.jsonl')))
    submit(part,jobs)


if __name__=='__main__':
    command=sys.argv[1]
    if command=='lock':
        freeze()
    elif command=='private':
        private_index(Path(sys.argv[2]))
    else:
        assert command in ('test','real')
        launch(command)
