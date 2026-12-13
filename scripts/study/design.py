import json
from hashlib import sha256
from pathlib import Path

data=Path('data/front_v2/independent01')
run=Path('runs/main')
system=run/'_system'


def digest(s):
    return sha256(s.encode()).hexdigest()


def read(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def store(path, rows):
    content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
    if path.exists() and path.read_text()!=content:
        raise ValueError(f'Changed sample: {path}')
    path.write_text(content)


def partition(rows):
    houses=sorted({r['house_id'] for r in rows}, key=digest)
    cal=set(houses[:40])
    ordered=sorted(rows,key=lambda r:digest(r['id']))
    return tuple([r for r in ordered if (r['house_id'] in cal)==flag] for flag in (False,True))


def select(rows,n):
    groups={}
    seen=set()
    for r in sorted(rows,key=lambda r:digest('sample-17-'+r['id'])):
        if r['house_id'] not in seen:
            groups.setdefault(r['room_type'],[]).append(r)
            seen.add(r['house_id'])
    return [r for i in range(len(rows)) for group in groups.values() for r in group[i:i+1]][:n]


if __name__=='__main__':
    system.mkdir(parents=True,exist_ok=True)
    check=json.loads((data/'_system/validation.json').read_text())
    assert check['ok'] and not check['partial']
    train,cal=partition(read(data/'train.jsonl'))
    assert len(train)==3180 and len(cal)==120
    store(system/'train.jsonl',train)
    store(system/'calibration.jsonl',cal)
    store(system/'overfit.jsonl',train[:16])
    store(system/'validation.jsonl',select(read(data/'validation.jsonl'),16))
    for name in ['test','test_openings']:
        rows=read(data/(name+'.jsonl'))
        store(system/(name+'.jsonl'),rows)
        store(system/(name+'_blind.jsonl'),select(rows,12))
