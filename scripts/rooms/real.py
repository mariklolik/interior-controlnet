import fcntl
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import yaml

from scripts.editor import data


def prepare(image):
    small=ImageOps.contain(image,(512,512),method=Image.Resampling.LANCZOS)
    w,h=small.size
    l,t=(512-w)//2,(512-h)//2
    border=((t,512-t-h),(l,512-l-w),(0,0))
    return np.pad(np.asarray(small),border,mode='edge'),(l,t,l+w,t+h)


def restore(rgb,box,size):
    return Image.fromarray(rgb).crop(box).resize(size,Image.Resampling.LANCZOS)


def agreed(a,b):
    return a['status']==b['status']=='accept' and a['input_sha256']==b['input_sha256']


def read(path):
    return json.loads(path.read_text())


def write(path,row):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(row,sort_keys=True))
    tmp.replace(path)


def batches(root,work,n):
    system=root/'_system'
    checked=system/'judge/checked'
    seen=set()
    ready={}
    while True:
        done=(system/'review.exit').exists()
        if done and (system/'review.exit').read_text().strip()!='0':
            raise RuntimeError('Review stopped')
        for path in sorted(set(checked.glob('*.json'))-seen):
            seen.add(path)
            b=read(path)
            if b['status']=='accept' and agreed(read(system/'registry'/path.name),b):
                ready[path.stem]=b['input_sha256']
        locks=[]
        batch=[]
        while ready and len(batch)<n:
            sid,digest=ready.popitem()
            folder=work/'staging'/sid
            folder.mkdir(exist_ok=True)
            lock=(folder/'lock').open('a')
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            if (folder/'result.json').exists():
                lock.close()
                continue
            locks.append(lock)
            path=root/'images'/(sid+'.png')
            if not path.exists():
                path=system/'temporary'/path.name
            assert data.sha(path)==digest
            with Image.open(path) as im:
                x,box=prepare(im.convert('RGB'))
                batch.append((folder,x,box,im.size,digest))
        if batch:
            yield batch
            for lock in locks:
                lock.close()
        elif done:
            return
        else:
            time.sleep(5)


def run(root,dest):
    import torch
    from scripts.editor.generate import MODES, load, maps_for, key_of
    dest.mkdir(exist_ok=True)
    data.WORK=work=dest/'_system'
    (work/'staging').mkdir(parents=True,exist_ok=True)
    base=data.ROOT/'_system/final_config.yaml'
    cfg=yaml.safe_load(base.read_text())
    checkpoint=Path(cfg['checkpoint'])
    assert data.sha(checkpoint)==cfg['checkpoint_sha256']
    assert cfg['resolution']==512 and cfg['guidance']==1 and cfg['scheduler']=='DDIM'
    prompt='Furnish this empty living room. Keep the walls, floor, windows and doors in place.'
    config=dict(base=data.sha(base),seed=17,config=cfg,prompt=prompt,source=str(root),
                group='listing',selection='all final accepted',resize='contain with edge padding, invert after decode',
                code=data.sha(Path(__file__)))
    stamp=work/'config.json'
    with (work/'guard').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if stamp.exists():
            assert read(stamp)==config
        else:
            write(stamp,config)
    torch.manual_seed(config['seed'])
    count=0
    with torch.no_grad():
        editor=load(checkpoint,MODES['D'])
        for batch in batches(root,work,cfg['batch']):
            start=time.monotonic()
            images=[b[1] for b in batch]
            texts=editor.text([prompt]*len(images))
            x=editor.encode(images)
            maps=maps_for(editor,MODES['D'],images,[],False)
            g=torch.Generator(device='cuda').manual_seed(config['seed'])
            noise=torch.randn((1,*x.shape[1:]),generator=g,device='cuda').expand_as(x)
            results=[{} for _ in images]
            for mode,names in MODES.items():
                torch.cuda.reset_peak_memory_stats()
                tick=time.monotonic()
                controls={k:(cfg[k],maps[k]) for k in names}
                pixels=editor.decode(editor.sample(x,texts,noise.clone(),controls,steps=cfg['steps']))
                elapsed=(time.monotonic()-tick)/len(images)
                for i,(folder,_,box,size,digest) in enumerate(batch):
                    path=folder/(mode+'.png')
                    restore(pixels[i],box,size).save(path,compress_level=2)
                    results[i][mode]=dict(sha256=data.sha(path),seconds=elapsed,
                                          peak_mib=torch.cuda.max_memory_allocated()//2**20)
            for i,(folder,_,box,size,digest) in enumerate(batch):
                write(folder/'result.json',dict(input_sha256=digest,config=key_of(config),
                                                box=box,size=size,modes=results[i]))
            count+=len(batch)
            print(count,round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    run(*map(Path,sys.argv[1:]))
