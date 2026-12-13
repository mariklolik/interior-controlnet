from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import json

import pandas as pd
from PIL import Image
import yaml

from design import data, run, system, read
from selection import sha, metrics
from report import paired, summarize

fields=['bf1','bf1_present','absrel','visible','depth_coverage','furnished','quality','copy',
        'floor_f1','wall_f1','window_f1','door_f1','common_bf1','common_absrel','common_visible',
        'door_occlusion','measured_n','outside_n','out_of_range_n','near_door_n','support_crossing_n']


def verify_set(rows,ids,seeds,modes):
    keys={(r['id'],r['seed'],r['mode']) for r in rows}
    expected=set(product(ids,seeds,modes))
    if keys!=expected or len(rows)!=len(expected):
        raise ValueError(f'rows {len(rows)}, missing {len(expected-keys)}, extra {len(keys-expected)}')


def verify_png(row):
    path=Path(row['path'])
    assert sha(path)==row['sha256']
    with Image.open(path) as im:
        im.load()
        assert im.size==(512,512) and im.mode=='RGB'


def collect(name,manifest,modes,seeds):
    inputs=read(system/f'{manifest}.jsonl')
    ids=[r['id'] for r in inputs]
    records=read(system/'editor/generation'/name/'records.jsonl')
    errors=[r for r in records if 'error' in r]
    success=list({r['path']:r for r in records if 'error' not in r}.values())
    verify_set(success,ids,seeds,modes)
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(verify_png,success))
    rows=metrics(name)
    verify_set(rows.to_dict('records'),ids,seeds,modes)
    cols=['id','seed','mode']
    selected=cols+['path','sha256','seconds','peak_mib','preprocess']
    combined=rows.merge(pd.DataFrame(success)[selected],on=cols,validate='one_to_one')
    combined['split']=name
    extra={r['id']:r.get('focus','ordinary') for r in inputs}
    combined['focus']=combined.id.map(extra)
    objects=pd.DataFrame(read(system/'metrics'/name/'objects.jsonl'))
    objects['split']=name
    objects['scale_source']='synthetic camera and floor'
    return combined,objects,errors


def main():
    cfg=yaml.safe_load((system/'final_config.yaml').read_text())
    assert sha(system/'protocol.yaml')==cfg['protocol']
    assert sha(cfg['checkpoint'])==cfg['checkpoint_sha256']
    assert sha(data/'_system/manifest.json')==cfg['manifest']
    for path,checksum in cfg['code'].items():
        assert sha(path)==checksum
    frames,objects,errors,contrasts,summary=[],[],[],[],[]
    for name in ['baseline','adapted','oracle','test','test_openings']:
        final=name.startswith('test')
        frame,obj,bad=collect(name,name if final else 'validation','BD' if name=='oracle' else 'ABCD',
                              cfg['seeds'] if final else [17])
        frames.append(frame)
        objects.append(obj)
        errors.extend(bad)
        groups=[('all',frame)]
        if final:
            groups.extend(frame.groupby('room_type'))
            if name=='test_openings':
                groups.extend(frame.groupby('focus'))
            else:
                for kind in ['window','door']:
                    groups.append((kind,frame[frame[kind+'_ref_px']>0]))
        for group,part in groups:
            if part.empty:
                continue
            names=[k for k in fields+['seconds','peak_mib'] if k in part]
            table=summarize(part,names).reset_index()
            summary.append(table.assign(split=name,group=group))
            if final:
                contrasts.append(paired(part,names).assign(split=name,group=group))
    all_rows=pd.concat(frames,ignore_index=True)
    all_rows.to_csv(run/'results.csv',index=False)
    all_rows[['split','house_id','id','seed','mode','path','sha256']].to_csv(run/'generations.csv',index=False)
    pd.concat(objects,ignore_index=True).to_csv(run/'dimensions.csv',index=False)
    pd.concat(contrasts).to_csv(run/'contrasts.csv',index=False)
    pd.concat(summary).to_csv(run/'summary.csv',index=False)
    (system/'errors.json').write_text(json.dumps(errors))
    print(all_rows.groupby(['split','mode']).size(),len(errors))


if __name__=='__main__':
    main()
