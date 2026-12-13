from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import shutil
import sys
import time

import pandas as pd
from PIL import Image,ImageDraw,ImageFont,ImageOps

from scripts.rooms.real import data,read,write
from scripts.study.report import summarize,paired


def select(rows):
    eligible=[r for r in rows if r['furnished'] and r['source_fraction']<.01 and
              r['visible']>.45 and r['rho'] and r['rho']>.5 and r['bf1_present']]
    return max(eligible,key=lambda r:r['bf1_present']+.3*r['rho'],default=None)


def compose(groups):
    width=440
    canvas=Image.new('RGB',(5*width+32,72+360*len(groups)),'#122537')
    pen=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('DejaVuSans.ttf',24)
    for i,title in enumerate(['X   Исходник','A   Без карт','B   Глубина','C   Контуры','D   Обе карты']):
        pen.text((i*width+28,21),title,font=font,fill='white')
    for j,paths in enumerate(groups):
        for i,path in enumerate(paths):
            with Image.open(path) as im:
                thumb=ImageOps.contain(im,(width-12,348),method=Image.Resampling.LANCZOS)
                canvas.paste(thumb,(16+i*width+(width-thumb.width)//2,66+j*360+(348-thumb.height)//2))
    return canvas


def collect(root,run):
    system=root/'_system'
    work=run/'_system'
    source=read(system/'manifest.json')
    validation=read(system/'validation.json')
    assert validation['ok'] and validation['manifest_sha256']==data.sha(system/'manifest.json')
    salt=(system/'key').read_bytes()
    config=read(work/'config.json')
    fingerprint=sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    items=read(system/'registry_final.json')
    selected=[r for r in items if r['final']=='accept']
    assert len(selected)==validation['kept']
    assert set(r['sample_id'] for r in selected)==set(source['files'])
    write(work/'selection.json',[r['sample_id'] for r in selected])
    def check(row):
        sid=row['sample_id']
        folder=work/'staging'/sid
        dest=run/'generated'/sid/str(config['seed'])
        stamp=read(folder/'result.json')
        result=read(folder/'scores.json')
        assert result['stamp']==data.sha(folder/'result.json')
        assert stamp['input_sha256']==row['input_sha256'] and stamp['config']==fingerprint
        assert stamp['size']==row['size'] and set(stamp['modes'])==set(result['scores'])==set('ABCD')
        group=hmac.digest(salt,b'listing-'+str(row['source']['item_id']).encode(),'sha256').hex()[:32]
        dest.mkdir(exist_ok=True,parents=True)
        for mode,meta in stamp['modes'].items():
            path=dest/(mode+'.png')
            if not path.exists():
                (folder/path.name).rename(path)
            assert data.sha(path)==meta['sha256'] and path.stat().st_mode&0o077==0
            with Image.open(path) as im:
                im.load()
                assert list(im.size)==row['size'] and im.mode=='RGB' and not im.getexif()
            meta.update(id=sid,house_id=group,mode=mode,seed=config['seed'],path=str(path.relative_to(run)),
                        input_sha256=row['input_sha256'],**result['scores'][mode])
        return list(stamp['modes'].values())
    with ThreadPoolExecutor(12) as pool:
        return [v for group in pool.map(check,selected) for v in group]


def illustrate(root,run,rows):
    gallery={}
    for r in rows:
        gallery.setdefault(r['id'],{})[r['mode']]=run/r['path']
    def paths(sid):
        return [root/'images'/(sid+'.png')]+[gallery[sid][m] for m in 'ABCD']
    chosen=select(rows)
    cases=list(gallery)
    compose([paths(k) for k in cases[:5]]).save(run/'preview.jpg',quality=94)
    if chosen:
        sid=chosen['id']
        compose([paths(sid)]).save(run/'comparison.jpg',quality=96)
        shutil.copyfile(gallery[sid][chosen['mode']],run/'example.png')
    with (run/'index.html').open('w') as f:
        f.write('<!doctype html><html lang="ru"><meta charset="utf-8"><title>Комнаты</title>'
                '<style>body{background:#122537;color:white;font:16px sans-serif}header,section{display:grid;'
                'grid-template-columns:repeat(5,1fr);gap:8px;margin:12px}header{position:sticky;top:0;'
                'background:#122537;padding:16px 0}img{width:100%;height:auto}</style><header>'
                '<b>Исходник</b><b>A · Без карт</b><b>B · Глубина</b><b>C · Контуры</b><b>D · Обе карты</b></header>')
        for sid in cases:
            f.write('<section>')
            for path in paths(sid):
                url=os.path.relpath(path,run)
                f.write(f'<a href="{url}"><img loading="lazy" src="{url}" alt="Комната"></a>')
            f.write('</section>')
        f.write('</html>')
    return chosen


def deliver(root,run):
    work=run/'_system'
    rows=collect(root,run)
    frame=pd.DataFrame(rows)
    assert not frame.duplicated(['id','mode']).any() and frame.path.nunique()==len(frame)
    assert len(frame)==4*frame.id.nunique()
    frame.to_csv(run/'results.csv',index=False)
    metrics=['furnished','bf1','bf1_present','rho','visible','common_visible','common_bf1','common_rho',
             'quality','seconds','source_fraction','relevant_fraction','floor_f1','wall_f1','window_f1','door_f1']
    means=summarize(frame,metrics)
    means.to_csv(run/'summary.csv')
    paired(frame,metrics).to_csv(run/'contrasts.csv',index=False)
    example=illustrate(root,run,rows)
    files=[*run.glob('*.csv'),*run.glob('*.jpg'),*run.glob('*.png'),run/'index.html',
           work/'config.json',work/'selection.json',*Path('scripts/rooms').glob('*.py')]
    report=dict(count=len(frame),inputs=frame.id.nunique(),listings=frame.house_id.nunique(),
                distinct=frame.sha256.nunique(),example=example,
                source_manifest=data.sha(root/'_system/manifest.json'),outputs_checked=True,
                hashes={str(p):data.sha(p) for p in files},completed=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    write(work/'manifest.json',report)
    print({k:v for k,v in report.items() if k not in ('example','hashes')})
    print(means[metrics].round(4).to_string())


if __name__=='__main__':
    os.umask(0o077)
    deliver(*map(Path,sys.argv[1:]))
