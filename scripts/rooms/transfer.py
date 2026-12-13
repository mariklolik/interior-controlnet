import fcntl
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.stats import spearmanr

from scripts.metrics.scores import STRUCTURE, boundaries, furniture, visible
from scripts.rooms.real import data, read, write


def rank_agreement(x,y,mask):
    good=mask & np.isfinite(x) & np.isfinite(y)
    if good.sum()<128:
        return None
    a,b=x[good][::8],y[good][::8]
    if np.ptp(a)==0 or np.ptp(b)==0:
        return None
    return float(spearmanr(a,b).statistic)


def measure(images,segs,depths,quality):
    layout=STRUCTURE[segs[0]]
    masks=[visible(s) for s in segs[1:]]
    common=np.logical_and.reduce(masks)
    result={}
    for i,mode in enumerate('ABCD',1):
        keep=masks[i-1]
        seg=segs[i]
        change=cv2.absdiff(images[0],images[i]).mean()/255
        row=furniture(seg,'LivingRoom',change)
        row.update(quality=float(quality[i]),source_quality=float(quality[0]),
                   source_fraction=furniture(segs[0],'LivingRoom',0)['relevant_fraction'])
        for prefix,mask in [('',keep),('common_',common)]:
            scores=boundaries(layout,STRUCTURE[seg],mask)
            scores['rho']=rank_agreement(depths[0],depths[i],mask)
            row.update({prefix+k:v for k,v in scores.items()})
        result[mode]=row
    return result


def rgb(path):
    with Image.open(path) as im:
        return np.array(ImageOps.contain(im.convert('RGB'),(512,512),method=Image.Resampling.LANCZOS))


def evaluate(root,run):
    from scripts.metrics.models import Models
    model=Models()
    work=run/'_system'
    seen=set()
    count=0
    start=time.monotonic()
    while True:
        done=(work/'generated').exists()
        for folder in sorted(set((work/'staging').iterdir())-seen):
            stamp=folder/'result.json'
            if not stamp.exists():
                continue
            seen.add(folder)
            with (folder/'eval.lock').open('a') as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                out=folder/'scores.json'
                if out.exists():
                    assert read(out)['stamp']==data.sha(stamp)
                    continue
                source=root/'images'/(folder.name+'.png')
                if not source.exists():
                    source=root/'_system/temporary'/source.name
                images=[rgb(source)]+[rgb(folder/(m+'.png')) for m in 'ABCD']
                values=measure(images,*model(images))
                write(out,dict(stamp=data.sha(stamp),scores=values))
                count+=1
                if count%20==0 or count==1:
                    print(count,round(time.monotonic()-start,1),flush=True)
        if done:
            return
        time.sleep(3)


if __name__=='__main__':
    os.umask(0o077)
    evaluate(*map(Path,sys.argv[1:]))
