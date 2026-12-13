import json
import sys
from hashlib import file_digest
from pathlib import Path

import pandas as pd
import yaml

from design import data, run, system, read, store


def winner(frame):
    passed=frame[frame.furnished>=.90]
    pool=passed if len(passed) else frame[frame.furnished==frame.furnished.max()]
    return pool.sort_values(['bf1','absrel'],ascending=[False,True],kind='stable').index[0]


def sha(path):
    with open(path,'rb') as f:
        return file_digest(f,'sha256').hexdigest()


def freeze(name,settings):
    path=system/f'{name}.yaml'
    text=yaml.safe_dump(settings,allow_unicode=True,sort_keys=False)
    if path.exists() and path.read_text()!=text:
        raise ValueError(f'Cannot change {name}')
    path.write_text(text)
    path.with_suffix('.sha256').write_text(f'{sha(path)}  {path}\n')


def metrics(stage):
    return pd.DataFrame(read(system/'metrics'/stage/'rows.jsonl'))


def choose(stages,mode):
    result=[]
    for stage in stages:
        df=metrics(stage)
        part=df.loc[df['mode']==mode]
        assert len(part)==len(read(system/'validation.jsonl'))==part.id.nunique()
        result.append(dict(stage=stage,mode=mode,**part[['bf1','absrel','furnished','quality']].mean().to_dict()))
    scores=pd.DataFrame(result).set_index('stage')
    selected=winner(scores)
    scores['selected']=scores.index==selected
    scores.to_csv(run/f'selection_{mode}.csv')
    return selected


def freeze_final():
    editor=system/'editor'
    epoch=choose(['epoch1','epoch2','epoch3'],'A')
    checkpoint=editor/'main'/f'epoch-{epoch[-1]}.pt'
    scales={m:float(choose(['scale04','scale07','scale10'],m)[-2:])/10 for m in 'BC'}
    common=dict(checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
                depth=scales['B'],canny=scales['C'],guidance=1.,steps=25,batch=8,scheduler='DDIM',
                seeds=[17,42,123],modes=list('ABCD'),resolution=512)
    freeze('final_config',dict(**common,protocol=sha(system/'protocol.yaml'),
           manifest=sha(data/'_system/manifest.json'),weights=json.loads(Path('scripts/editor/weights.json').read_text()),
           indices={s:sha(system/f'{s}.jsonl') for s in ('test','test_openings','validation')},
           code={str(p):sha(p) for p in sorted(Path('scripts').glob('*/*.py')) if p.parent.name in ('editor','metrics')}))
    print(common)


if __name__=='__main__':
    if sys.argv[1]=='epoch':
        print(choose(['epoch1','epoch2','epoch3'],'A')[-1])
    else:
        freeze_final()
