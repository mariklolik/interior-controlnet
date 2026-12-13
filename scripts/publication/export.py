import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile
import sys
import re

import pandas as pd
import numpy as np
from PIL import Image
from scripts.xl.inputs import home,system,read
from scripts.editor.data import sha
from scripts.publication.stats import paper,root,calculate


def allowed(df):
    bad=r'(?i)(?:^|/)(?:real|private|avito_empty_rooms|\.\.)(?:/|$)|^/|https?://|/Users/|/home/'
    for k in df.select_dtypes(include=['object','string']).columns:
        if df[k].astype(str).str.contains(bad,regex=True).any():
            raise ValueError(f'not portable {k}')


def validate(r):
    if r['status']!='ok':
        return
    for key,hashkey in [('raw','raw_sha256'),('output','sha256'),('mask','mask_sha256'),('x','input_sha256')]:
        path=Path(r[key])
        assert sha(path)==r[hashkey]
        with Image.open(path) as im:
            im.load()
            assert im.size==(512,512) and im.format=='PNG'
    x=np.array(Image.open(r['x']))
    y=np.array(Image.open(r['output']))
    keep=np.array(Image.open(r['mask']))==0
    assert np.array_equal(x[keep],y[keep])


def labels():
    for row in read(home/'test.jsonl'):
        layout=np.asarray(Image.open(home/row['layout_x']))
        area=json.loads((home/row['geometry']).read_text())['floor_area_m2']
        yield row['id'],dict(floor_area_m2=area,has_window=int((layout==4).any()),has_door=int((layout==5).any()))


def attach(df,meta):
    for k in next(iter(meta.values())):
        column=df.id.map({i:r[k] for i,r in meta.items()})
        assert (df[k].isna() | df[k].eq(column)).all() and column.notna().all()
        df[k]=column
    return df


def export(part):
    assert part in ('test','compare')
    folder=root/part/'metrics'
    results=read(folder/'rows.jsonl')
    frame=pd.DataFrame(results)
    if part=="test":
        attach(frame,dict(labels()))
    allowed(frame)
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(validate,results))
    frame.to_csv(paper/f'{part}.csv',index=False)
    objects=pd.DataFrame(read(folder/'objects.jsonl'))
    allowed(objects)
    objects.to_csv(paper/f'{part}_objects.csv',index=False)
    calculate(paper,part)


def extra():
    src=system/"queue/explore/metrics/rows.jsonl"
    df=pd.DataFrame(read(src))
    allowed(df)
    assert len(df)==90 and set(df["mode"])=={"margin","subject","both"}
    for r in read(src):
        validate(r)
    ref=pd.read_csv(paper/"compare.csv").query("repeat==0 and mode=='A'")
    all_rows=pd.concat([ref,df],ignore_index=True)
    assert all_rows.groupby("id").seed.nunique().eq(1).all() and len(all_rows)==120
    all_rows.to_csv(paper/"extra.csv",index=False)
    from scripts.publication.stats import summary
    summary(all_rows).to_csv(paper/"extra_summary.csv",index=False)


def common():
    training=system/'training'
    cal=system/'calibration'
    for name in ('protocol.yaml','final_config.yaml','grid.json','best.json','epochs.json','schedule.jsonl'):
        copyfile(system/name,paper/name)
    for name in ('summary.csv','dimensions.csv','validation_dimensions.csv','reliable.json','ranges.json'):
        copyfile(cal/name,paper/('calibration_'+name))
    for name in ('split_audit.json','blocked.json','holdout_manifest.json'):
        copyfile(home/'_system'/name,paper/name)
    for name in ('summary.json','history.jsonl','decisions.jsonl','config.jsonl'):
        copyfile(training/'main'/name,paper/name)
    for model in ['pilot','pilot_mse']:
        copyfile(training/model/'probe.jsonl',paper/(model+'.jsonl'))
    best=json.loads((system/'best.json').read_text())
    check=training/'isolated'/best['tag']/'verification.json'
    copyfile(check,paper/'isolation.json')
    copyfile(training/'hash.sha256',paper/'weights.sha256')
    copyfile(home/'train.jsonl',paper/'training_pairs.jsonl')
    copyfile(home/'filtered.jsonl',paper/'excluded.jsonl')
    tags=['baseline','short_prompt','mapchange']
    tags.extend(r['tag'] for r in json.loads((system/'epochs.json').read_text()))
    tags.extend(json.loads((system/'grid.json').read_text())['scores'].keys())
    tests=[]
    for tag in tags:
        base=system/'queue'/tag
        rows=read(base/'metrics/rows.jsonl')
        inputs=read(base/'results.jsonl')
        for r,v in zip(rows,inputs,strict=True):
            assert r['output']==v['output']
            if 'depth_scale' not in r:
                r['depth_scale']=r.get('scale')
            tests.append(r|dict(tag=tag,scale=v['scale']))
    df=pd.DataFrame(tests)
    allowed(df)
    df.to_csv(paper/'tuning.csv',index=False)
    lic=paper/'licenses'
    lic.mkdir(exist_ok=True)
    for name in ['FRONT.pdf','FUTURE.txt','SDXL.md']:
        copyfile(system/'terms'/name,lic/name)
    copyfile('scripts/xl/literature.md',paper/'literature.md')


if __name__=='__main__':
    paper.mkdir(exist_ok=True)
    for stage in sys.argv[1:]:
        if stage=='common':
            common()
        elif stage=="extra":
            extra()
        else:
            export(stage)
