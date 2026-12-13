from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import random

import cv2
import numpy as np

from scripts.xl.inputs import home,read,store,data,kind,instruction,digest

cv2.setNumThreads(1)


def category(label):
    label=label.lower()
    if label.endswith(' bed') or label=='bed':
        return 'bed'
    if label.endswith('sofa'):
        return 'sofa'
    return {'dining table':'table','dining chair':'chair','nightstand':'nightstand',
            'coffee table':'coffee'}.get(label)


def target(x,y,ids,selected,s):
    obj=np.isin(ids,selected)
    hull=cv2.convexHull(cv2.findNonZero(obj.astype('u1')))
    mask=cv2.fillConvexPoly(np.zeros_like(ids,'u1'),hull,1)
    rng=random.Random(s)
    r=rng.randint(19,41)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
    mask=cv2.dilate(mask,kernel,anchor=(r+rng.randint(-8,8),r+rng.randint(-8,8))).astype(bool)
    dist=cv2.distanceTransform((~obj).astype('u1'),cv2.DIST_L2,5)
    alpha=np.clip((18-dist)/16,0,1)*((ids==0)|obj)*mask
    alpha=alpha[...,None]
    return mask,(x*(1-alpha)+y*alpha).round().astype('u1')


def occluded(obj,z):
    far=cv2.dilate(np.where(obj,z,0).astype("f"),np.ones((5,5),"u1"))
    ring=(far>0)&~obj
    return ((z>0)&(z+250.<far)&ring).sum()>.08*ring.sum()


def build(row):
    ids=cv2.imread(str(data/row['instances_y']),-1)
    boxes=json.loads((data/row['geometry']).read_text())['boxes']
    cats={b['instance']:category(b['category']) for b in boxes}
    wanted=kind(row['room_type'])
    areas=np.bincount(ids.ravel())
    mains=[i for i in np.flatnonzero(areas)[1:] if cats[i]==wanted]
    if not mains:
        return 'missing_main'
    main=max(mains,key=areas.__getitem__)
    if areas[main]<.023*ids.size:
        return 'small'
    def clipped(i):
        return any(np.any(a==i) for a in (ids[:2],ids[-2:],ids[:,:2],ids[:,-2:]))
    if clipped(main):
        return 'cut'
    selected=[int(main)]
    other={'bed':'nightstand','sofa':'coffee','table':'chair'}[wanted]
    near=cv2.dilate((ids==main).astype('u1'),np.ones((101,101),'u1'))
    for i in sorted(np.unique(ids[near>0]),key=areas.__getitem__,reverse=True):
        if i and cats[i]==other and areas[i]>=700 and not clipped(i):
            selected.append(int(i))
            if len(selected)==(3 if wanted=='table' else 2):
                break
    if wanted=='table' and len(selected)==1:
        return 'no_chair'
    obj=np.isin(ids,selected)
    if occluded(obj,cv2.imread(str(data/row["depth_y"]),-1)):
        return "foreground_occlusion"
    leftover=(ids>0)&~obj
    border=cv2.dilate(obj.astype('u1'),np.ones((3,3),'u1')).astype(bool)&~obj
    if (border&leftover).sum()>.22*border.sum():
        return 'occluded'
    x,y=[cv2.imread(str(data/row[k])) for k in ('x','y')]
    mask,goal=target(x,y,ids,selected,int(digest(row['id'])[:8],16))
    if mask.mean()>.48 or mask.mean()<.05:
        return 'area'
    assert mask[obj].all() and np.array_equal(goal[~mask],x[~mask])
    path=home/'training'/row['id']
    path.mkdir(exist_ok=True,parents=True)
    m,t=path/'mask.png',path/'target.png'
    assert cv2.imwrite(str(m),mask.astype('u1')*255) and cv2.imwrite(str(t),goal)
    return dict(id=row['id'],house_id=row['house_id'],room_type=row['room_type'],x=str(data/row['x']),
                mask=str(m),target=str(t),prompt=instruction(row['room_type'],len(selected)>1),
                area=float(mask.mean()),instances=selected)


if __name__=='__main__':
    rows=read(home/'pool.jsonl')
    with ThreadPoolExecutor(12) as pool:
        results=list(pool.map(build,rows))
    chosen=[r for r in results if isinstance(r,dict)]
    store(home/'train.jsonl',sorted(chosen,key=lambda r:digest('order'+r['id'])))
    store(home/'filtered.jsonl',[dict(id=row['id'],reason=res) for row,res in zip(rows,results) if isinstance(res,str)])
    print(len(chosen),Counter(r['room_type'] for r in chosen),Counter(r for r in results if isinstance(r,str)))
