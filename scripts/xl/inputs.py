from pathlib import Path
from scripts.study.design import data,read,store,digest,partition,select

home=Path('data/xl01')
run=Path('reports/xl01')
system=run/'_system'
negative='empty, vacant, empty room, unfurnished, blurry, floating, fused objects, distorted proportions, plastic, toy, sketch, text, watermark, people, blocked doorway'


def seed(house,view,repeat):
    return int(digest(f'interior-v1|{house}|{view}|{repeat}')[:8],16)


def kind(room):
    if 'Bedroom' in room:
        return 'bed'
    if room=='DiningRoom':
        return 'table'
    return 'sofa'


def instruction(room,extra=False):
    subject={'bed':'bedroom, one made bed with pillows and a duvet',
             'table':'dining room, a dining table with chairs',
             'sofa':'living room, one upholstered two-seat sofa with armrests and seat cushions'}[kind(room)]
    if extra:
        subject+={'bed':', bedside table','table':'','sofa':', low coffee table'}[kind(room)]
    return f'Interior photograph of the same {subject}, realistic texture, resting on the floor, natural contact shadows, consistent lighting, clear path to the door.'


def blind(r,folder):
    return {k:r[k] for k in ('id','house_id','view','room_type')} | {'x':str(folder/r['x'])}


def split():
    home.mkdir(exist_ok=True,parents=True)
    train=read(data/'train.jsonl')
    val=read(data/'validation.jsonl')
    _,cal=partition(train)
    excluded={r['house_id'] for r in cal}
    ids=list(dict.fromkeys(r['house_id'] for r in train if r['house_id'] not in excluded))[:960]
    pool=[r for r in train if r['house_id'] in set(ids)]
    assert len(pool)==2880 and len(cal)==120 and len(val)==200
    assert not (set(ids)|excluded)&{r['house_id'] for r in val}
    for name,rows in [('pool',pool),('calibration',cal),('validation',val)]:
        store(home/(name+'.jsonl'),rows)
    choices=select(val,100)
    for name,rows in [('preview',select(pool,12)),('compare',choices[:30]),('tune',choices[30:])]:
        store(home/(name+'.jsonl'),[blind(r,data) for r in rows])


if __name__=='__main__':
    split()
