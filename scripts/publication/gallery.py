from pathlib import Path
import hashlib
import json
import sys
import pandas as pd
from PIL import Image,ImageOps,ImageDraw,ImageFont
from scripts.xl.inputs import home,system,read
from scripts.publication.stats import root,paper

modes=['A0','A','B','C','D']


def digest(house):
    return hashlib.sha256(house.encode()).hexdigest()


def choices(df):
    rows=df.query('repeat==0 and mode=="A" and status=="ok"').set_index('house_id')
    fail=rows[rows.success==0]
    return dict(random=min(rows.index,key=digest),
                typical=(rows.bf1-rows.bf1.median()).abs().idxmin(),
                failure=fail.bf1.idxmin() if len(fail) else rows.bf1.idxmin())


def panel(rows,titles,size=260):
    w=size+4
    h=size+6
    canvas=Image.new('RGB',(len(titles)*w,len(rows)*h+40),'#f1f5f8')
    draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('DejaVuSans-Bold.ttf',min(24,size//9))
    for j,title in enumerate(titles):
        draw.text((w*j+w//2,20),title,font=font,anchor='mm',fill='#11364b')
    for i,paths in enumerate(rows):
        for j,path in enumerate(paths):
            if path:
                with Image.open(path) as raw:
                    im=ImageOps.contain(raw.convert('RGB'),(size,size),method=Image.Resampling.LANCZOS)
                    canvas.paste(im,(j*w+(w-im.width)//2,i*h+40+(h-im.height)//2))
    return canvas


def strip(group,y=True):
    rows={r['mode']:r for r in group}
    x=rows['A']['x']
    return [x]+([x[:-5]+'y.png'] if y else [])+[rows[m]['output'] for m in modes]


def contact(part):
    paths=system/'queue'/part
    tasks=[r for p in sorted(paths.glob('*.done')) for r in read(p) if r['repeat']==0 and r['status']=='ok']
    if part=='compare':
        tasks.extend(r for r in read(system/'queue/base_compare/results.jsonl') if r['repeat']==0 and r['mode']=='A0' and r['status']=='ok')
    groups={}
    for t in tasks:
        groups.setdefault(t['house_id'],[]).append(t)
    keys=sorted((k for k,v in groups.items() if len(v)==5),key=digest)
    (system/f'{part}_order.json').write_text(json.dumps(keys))
    for i in range(0,len(keys),10):
        panel([strip(groups[k]) for k in keys[i:i+10]],['X','Y']+modes,158).save(system/f'{part}_{i}.jpg',quality=91)
    print(part,len(keys))


def ablation():
    f=pd.read_csv(paper/'extra.csv')
    d=f.pivot(index='house_id',columns='mode',values='success')
    keys=d[(d['A']==0)&(d['both']==1)].index
    b=pd.read_csv(paper/'compare.csv')
    names=['X','wide','A','margin','subject','both']
    samples=[]
    for i in keys[:3]:
        a=f[f.house_id==i].set_index('mode')
        wide=b[(b.house_id==i)&(b['mode']=='wide')&(b.repeat==0)].iloc[0].output
        samples.append([a.iloc[0].x,wide]+a.loc[names[2:],'output'].tolist())
    panel(samples,names,300).save(paper/'ablation.jpg',quality=93)


def publish():
    frame=pd.read_csv(paper/'test.csv')
    keys=choices(frame)
    keys['strong']=json.loads((system/'test_order.json').read_text())[int(sys.argv[2])]
    samples=[]
    for category,k in keys.items():
        group=frame[(frame.house_id==k)&(frame.repeat==0)]
        paths=strip(group.to_dict('records'))
        samples.append(paths)
        panel([paths],['X','Y']+modes,400).save(paper/(category+'.jpg'),quality=94)
        print(category,k[:6],group.iloc[0].seed,group.set_index('mode').success.to_dict())
    panel(samples,['X','Y']+modes,282).save(paper/'gallery.jpg',quality=93)
    (paper/'examples.json').write_text(json.dumps(keys,indent=2))


def examples():
    val=read(home/'tune_plans.jsonl')[0]
    x=Path(val['x'])
    (paper/'example.png').write_bytes(x.read_bytes())
    files=[x,str(x)[:-5]+'y.png',val['mask'],val['overlay'],val['depth'],val['canny']]
    panel([files],['X','Y','Маска','Защита','DPT','Canny'],310).save(paper/'inputs.jpg',quality=95)
    pairs=read(home/'train.jsonl')
    panel([[r[k] for k in ['x','mask','target']] for r in pairs[:3]],['X','Маска','Цель'],245).save(paper/'pairs.jpg',quality=94)


if __name__=='__main__':
    action=sys.argv[1]
    if action in ('test','compare'):
        contact(action)
    elif action=='publish':
        publish()
        ablation()
    elif action=='examples':
        examples()
