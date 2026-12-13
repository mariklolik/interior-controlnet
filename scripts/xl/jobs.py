from pathlib import Path
import json
import os
import time
import sys
import fcntl

from PIL import Image
import numpy as np

from scripts.xl.inputs import home,run,system,seed,negative,read,store
from scripts.xl.plan import blend
from scripts.editor.data import sha

queue=system/'queue'


def requests(rows,stage,modes,repeats,checkpoint=None,scale=1.,weight=.4,start=0.,alt=False):
    tasks=[]
    for mode in modes:
        for r in rows:
            for i in range(repeats):
                dest=run/stage/r['id']/str(i)/mode
                job={k:r[k] for k in ('id','room_type','house_id','view','x','prompt','protected','overlay')}
                job.update(mask=r['wide' if mode=='wide' else 'mask'],mode=mode,split=stage.split('/')[0],
                           repeat=i,seed=seed(r['house_id'],r['view'],i),status='pending',reason=r['reason'],
                           raw=str(dest/'raw.png'),output=str(dest/'out.png'),negative=negative,
                           depth=r['volume' if alt else 'depth'] if mode in ('B','D') else None,
                           canny=r['clean' if alt else 'canny'] if mode in ('C','D') else None,
                           checkpoint=None if mode in ('A0','wide') else checkpoint,scale=scale,
                           depth_weight=weight,canny_weight=weight,start=start)
                tasks.append(job)
    return tasks


def batch_groups(jobs):
    groups={}
    for j in jobs:
        with Image.open(j['x']) as im:
            key=(j['mode'],im.size,j['scale'],j['start'],j['depth_weight'],j['checkpoint'])
        groups.setdefault(key,[]).append(j)
    for i in range(0,max(map(len,groups.values())),4):
        for group in groups.values():
            if i<len(group):
                yield group[i:i+4]


def submit(name,tasks):
    out=queue/name
    out.mkdir(parents=True,exist_ok=True)
    store(out/'tasks.jsonl',tasks)
    for i,group in enumerate(batch_groups(tasks)):
        store(out/f'{i:05}.jobs',group)
    (out/'open').touch()


def finish(name,wait=True):
    path=queue/name
    tasks=read(path/'tasks.jsonl')
    while True:
        if list(path.glob('*.failed')):
            raise RuntimeError(f'{name} has failures')
        files=sorted(path.glob('*.done'))
        if len(files)==len(list(path.glob('*.jobs'))):
            break
        if not wait:
            return
        time.sleep(3)
    results=[r for p in files for r in read(p)]
    index={r['output']:r for r in results}
    assert len(tasks)==len(index)==len(results)
    ordered=[index[r['output']] for r in tasks]
    tmp=path/f'result.{os.getpid()}.tmp'
    store(tmp,ordered)
    tmp.replace(path/'results.jsonl')
    (path/'open').unlink(missing_ok=True)
    return ordered


def save(img,path):
    tmp=Path(path).with_suffix('.part')
    img.save(tmp,format='PNG',compress_level=2)
    tmp.replace(path)


def process(engine,tasks):
    import torch
    active=[]
    for r in tasks:
        r.update(input_sha256=sha(r['x']),mask_sha256=sha(r['mask']),seconds=0,
                 weights=sha(r['checkpoint']) if r['checkpoint'] else sha(system/'training/hash.sha256'),
                 status='refusal' if r['reason'] else 'pending')
        if not r['reason']:
            active.append(r)
    if not active:
        return
    args='x mask prompt negative seed depth canny depth_weight canny_weight start checkpoint scale'.split()
    torch.cuda.reset_peak_memory_stats()
    tick=time.monotonic()
    raw=engine.batch([{k:r[k] for k in args} for r in active])
    elapsed=(time.monotonic()-tick)/len(active)
    for im,r in zip(raw,active,strict=True):
        x=np.array(Image.open(r['x']).convert('RGB'))
        mask=np.array(Image.open(r['mask']))>0
        out=blend(x,np.asarray(im),mask)
        Path(r['output']).parent.mkdir(exist_ok=True,parents=True)
        save(im,r['raw'])
        save(Image.fromarray(out),r['output'])
        r.update(status='ok',sha256=sha(r['output']),raw_sha256=sha(r['raw']),seconds=elapsed,
                 batch=len(active),peak_mib=torch.cuda.max_memory_allocated()//2**20)


def worker():
    from scripts.xl.infer import Engine
    queue.mkdir(parents=True,exist_ok=True)
    engine=Engine()
    print('ready',flush=True)
    while not (queue/'stop').exists():
        for signal in sorted(queue.glob('*/open')):
            folder=signal.parent
            done=set(p.stem for p in folder.glob('*.done'))
            for p in sorted(folder.glob('*.jobs')):
                if p.stem in done or p.with_suffix('.failed').exists():
                    continue
                with p.open() as lock:
                    try:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    target=p.with_suffix('.done')
                    if target.exists():
                        continue
                    tasks=read(p)
                    try:
                        process(engine,tasks)
                    except Exception as e:
                        p.with_suffix('.failed').write_text(type(e).__name__)
                        raise
                    tmp=p.with_suffix('.partial')
                    store(tmp,tasks)
                    tmp.replace(target)
                    print(time.strftime('%T'),folder.name,p.stem,len(tasks),round(tasks[-1]['seconds'],2))
                if (queue/'stop').exists():
                    return
            if len(list(folder.glob('*.done')))==len(list(folder.glob('*.jobs'))):
                finish(folder.name,False)
        time.sleep(1)


if __name__=='__main__':
    if len(sys.argv)==1:
        worker()
    else:
        for stage in sys.argv[1:]:
            rows=read(home/(stage+'_plans.jsonl'))
            submit('base_'+stage,requests(rows,stage,['A0','wide'],4 if stage=='compare' else 1))
