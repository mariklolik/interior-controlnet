import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import orjson

from build import save, layout_key, phases, seed

cv2.setNumThreads(1)
fields = ('x','y','depth_x','depth_y','canny_x','layout_x','mask_y','instances_y')


def floor_error(camera, depth, mask, floor):
    v,u = np.nonzero(mask)
    a,b,c = camera['camera_to_world'][1]
    slope = (a*(u-camera['cx'])+b*(v-camera['cy']))/camera['fx']+c
    return float(np.median(np.abs(camera['eye'][1]+slope*depth[v,u]/1000-floor)))


def compare(x,y,mask):
    common = (x>0)&(y>0)&~mask
    loss = np.count_nonzero(((x>0) != (y>0)) & ~mask)
    return int(np.abs(x[common].astype('i4')-y[common]).max(initial=0)), int(loss)


def fingerprint(img):
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    coeff = cv2.dct(cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA).astype('f'))[:8,:8]
    return int.from_bytes(np.packbits(coeff>np.median(coeff)), 'big')


def verify(task):
    root, split, d = task
    base = Path(split)/d['house_id']
    assert d['geometry']==str(base/'record.json')
    r = orjson.loads((root/d['geometry']).read_bytes())
    assert all(r[k]==d[k] for k in ('house_id','room_id','room_type'))
    assert Path(r['source']).stem==r['house_id']
    f = r['frames'][d['view']]
    assert f['view']==d['view']
    images = {}
    for key in fields:
        name = f"{d['view']}_{key}.png"
        assert d[key]==str(base/name) and f['files'][key]==name
        data = (root/d[key]).read_bytes()
        assert sha256(data).hexdigest()==f['sha256'][key]
        img = cv2.imdecode(np.frombuffer(data,'u1'),-1)
        assert img.shape==((512,512,3) if key in ('x','y') else (512,512))
        assert img.dtype==('uint16' if key in ('depth_x','depth_y','instances_y') else 'uint8')
        images[key]=img
    mask = images['instances_y']>0
    assert np.array_equal(mask*255,images['mask_y'])
    assert abs(mask.mean()-d['mask_fraction']) < 1e-5 and .075 <= mask.mean() <= .56
    assert set(np.unique(images['instances_y']))-{0} <= {b['instance'] for b in r['boxes']}
    gray = cv2.cvtColor(images['x'], cv2.COLOR_BGR2GRAY)
    assert np.array_equal(cv2.Canny(cv2.GaussianBlur(gray,(5,5),1.1),30,85),images['canny_x'])
    x,y = images['depth_x'],images['depth_y']
    assert (x>0).mean()>=.75 and images['layout_x'].max()<=6
    err,loss = compare(x,y,mask)
    floor = (images['layout_x']==1)&(x>0)
    assert floor.any()
    c = f['camera']
    assert np.allclose(np.array(c['camera_to_world']).T @ c['camera_to_world'],np.eye(3),atol=1e-5)
    assert 1.32-1e-6 <= c['eye'][1]-r['floor_y_m'] <= 1.65+1e-6
    assert c['cx']==c['cy']==255.5 and 66 <= c['fov_deg'] <= 81
    median = floor_error(c,x,floor,r['floor_y_m'])
    openings = {}
    for kind in ('window','door'):
        objs = [o for o in f['openings'] if o['kind']==kind]
        if d.get('focus')==kind:
            assert any(o['eligible'] for o in objs)
        openings[kind]=[max((o['visible_fraction_'+v] for o in objs if o['area_fraction']>=.03),default=0) for v in ('x','y')]
    return dict(id=d['id'],house=d['house_id'],split=split,focus=d.get('focus'),floor_error_m=median,
                bg_max_mm=err,validity_changes=loss,mask_fraction=float(mask.mean()),openings=openings,
                room_type=d['room_type'],layout=layout_key(r['boxes']),valid_depth=float((x>0).mean()),
                rgb=[sha256(images[k].tobytes()).hexdigest() for k in ('x','y')],phash=fingerprint(images['y']))


def summary(rows):
    out = dict(pairs=len(rows), houses=len({a['house'] for a in rows}),
               types=Counter(a['room_type'] for a in rows),
               mask_p0_10_50_90_100=np.percentile([a['mask_fraction'] for a in rows],[0,10,50,90,100]).tolist())
    for kind in ('window','door'):
        for index,v in enumerate(('x','y')):
            seen=[a for a in rows if a['openings'][kind][index]>=.5]
            out[kind+'_'+v]=dict(frames=len(seen),houses=len({a['house'] for a in seen}))
    return out


def check(root, partial, workers):
    tasks = []
    counts = Counter()
    seen = set()
    hashes = {}
    for split in dict.fromkeys(s for s,*_ in phases):
        path = root/(split+'.jsonl')
        if not path.exists() and partial:
            continue
        hashes[path.name]=sha256(path.read_bytes()).hexdigest()
        rows = [orjson.loads(l) for l in path.read_bytes().splitlines()]
        houses = Counter(d['house_id'] for d in rows)
        assert seen.isdisjoint(houses)
        seen.update(houses)
        assert set(houses.values())=={next(v for s,_,v,_ in phases if s==split)}
        counts[split]=len(rows)
        if split=='test_openings' and not partial:
            assert Counter(d['focus'] for d in rows)==dict(window=100,door=100)
        tasks.extend((root,split,d) for d in rows)
    if not partial:
        assert counts==dict(train=3300,validation=200,test=200,test_openings=200)
    assert len({d['id'] for _,_,d in tasks})==len(tasks)
    with ProcessPoolExecutor(workers) as pool:
        rows=list(pool.map(verify,tasks,chunksize=8))
    system=root/'_system'
    save(system/'geometry.json',orjson.dumps(rows))
    near=[]
    for i,r in enumerate(rows):
        for j in range(i):
            if (r['phash'] ^ rows[j]['phash']).bit_count()<=5:
                near.append([rows[j]['id'],r['id']])
    rgb = [h for r in rows for h in r['rgb']]
    duplicates = len(rgb)-len(set(rgb))
    layouts = len(seen)-len({r['layout'] for r in rows})
    bad=[r['id'] for r in rows if r['bg_max_mm']>1 or r['validity_changes'] or r['floor_error_m']>.01]
    splits={s:summary([r for r in rows if r['split']==s]) for s in counts}
    files=sum(1 for s in counts for _ in (root/s).glob('*/*.png'))
    records=sum(1 for s in counts for _ in (root/s).glob('*/record.json'))
    ok=not (bad or duplicates or layouts) and files==8*len(tasks) and records==len(seen)
    report=dict(ok=ok,partial=partial,png=files,records=records,summary=summary(rows),splits=splits,
                max_floor_median_m=max(r['floor_error_m'] for r in rows),max_bg_mm=max(r['bg_max_mm'] for r in rows),
                validity_changes=sum(r['validity_changes'] for r in rows),bad=bad,rgb_duplicates=duplicates,
                repeated_layouts=layouts,near_pairs=near)
    save(system/'validation.json',orjson.dumps(report,option=orjson.OPT_INDENT_2))
    code={p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    save(system/'manifest.json',orjson.dumps(dict(seed=seed,independent=True,partial=partial,validated=ok,
         indices=hashes,code=code,archives=(system/'archives'/'SHA256SUMS').read_text().splitlines(),
         validation_sha256=sha256((system/'validation.json').read_bytes()).hexdigest())))
    print(orjson.dumps(report).decode())
    assert ok


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--workers',type=int,default=8)
    check(**vars(parser.parse_args()))
