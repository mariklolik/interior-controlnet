from collections import Counter
import json
from pathlib import Path
import sys
import time
from batch import process,write

revision='Qwen/Qwen2.5-VL-7B-Instruct@cc594898137f460bfe9f0759e9844b3ce807cfb5 vllm=0.22.0 ctx=4096'


def batches(n,end):
    while n<end:
        n=min(end,(n//1000+1)*1000)
        yield n


def profile(rows):
    fields=['room_type','interior_type','finish_type']
    total=sum(r['records'] for r in rows)
    joint=Counter()
    counts={k:Counter() for k in fields}
    for r in rows:
        mask=''.join(str(int(r[k] is not None)) for k in fields)
        joint[mask]+=r['records']
        for k in fields:
            counts[k][r[k] or 'missing']+=r['records']
    return dict(total=total,null={k:v['missing']/total for k,v in counts.items()},joint=joint,counts=counts)


def ports(system):
    values=[int((system/'port').read_text())]
    for path in sorted(system.glob('replica*/models.json')):
        assert json.loads(path.read_text())['data'][0]['id']=='rooms'
        values.append(int(path.with_name('port').read_text()))
    return values


def run(root,end,parallel):
    system=root/'_system'
    src=system/'queries'
    candidates=json.loads((src/'candidates.json').read_text())['rows']
    assert len(candidates)==len({r['image_id'] for r in candidates})<=30000
    write(system/'profile.json',profile(json.loads((src/'profile.json').read_text())['rows']))
    end=min(end,len(candidates))
    sizes=list(batches(0,end))
    existing=system/'inputs.json'
    if existing.exists():
        n=len(json.loads(existing.read_text()))
        sizes=[s for s in sizes if s>=n]
    prior=[]
    for size in sizes:
        start=time.monotonic()
        servers=ports(system)
        prior=process(root,candidates[:size],servers,revision,workers=8,inflight=parallel*len(servers),prior=prior)
        timing=dict(n=size,seconds=round(time.monotonic()-start,2),statuses=Counter(r['status'] for r in prior))
        print(json.dumps(timing),flush=True)
        write(system/f'progress_{size}.json',timing)
        if sum(r['status']=='error' for r in prior[-min(1000,size):])>min(1000,size)*.15:
            raise RuntimeError('systematic errors')


if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
