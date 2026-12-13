import multiprocessing as mp
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import orjson

from build import pin
from holdout import CPUS, META, OLD, ROOT, SEED, SPLITS, check, digest, groups, quota, read, write
from validate import summary


def neighbors(rows):
    for i,r in enumerate(rows):
        for j,s in enumerate(rows[:i]):
            hx = (r['xhash'] ^ s['xhash']).bit_count()
            hy = (r['phash'] ^ s['phash']).bit_count()
            if min(hx,hy) <= 5:
                yield i,j,hx,hy


def derivation(parents, children):
    mapping = {r['id']:r['house_id'] for r in parents}
    assert len({r['id'] for r in children}) == len(children)
    assert all(mapping[r['id']] == r['house_id'] for r in children)
    return {r['house_id'] for r in children}


def near_metrics(prior, split):
    rows = {r['id']:r for s in SPLITS for r in read(OLD/(s+'.jsonl'))}
    for i,j,hx,hy in neighbors(prior):
        assert i < 3900
        a,b = prior[i],prior[j]
        left,right = [rows[r['id']] for r in (a,b)]
        d1,d2 = [cv2.imread(str(OLD/r['depth_x']),-1).astype('i') for r in (left,right)]
        both = (d1 > 0) & (d2 > 0)
        yield dict(pair=[a['id'],b['id']], groups=[split.get(r['id'],r['split']) for r in (a,b)],
                   hamming_x=hx, hamming_y=hy, common_depth_fraction=both.mean().item(),
                   median_depth_difference_mm=float(np.median(np.abs(d1[both]-d2[both]))),
                   same_layout=a['layout']==b['layout'], same_camera=a['camera']==b['camera'])


def report():
    prior = read(META/'prior.jsonl')
    old = {r['id']:r for s in SPLITS for r in read(OLD/(s+'.jsonl'))}
    key = {r['id']:r for r in prior}
    names = ['pool','calibration','validation','test','train','filtered','preview','tune','compare']
    parts = {s:read(ROOT/(s+'.jsonl')) for s in names}
    pool,cal,val,test,train,filtered,preview,tune,compare = parts.values()
    assert [len(p) for p in (pool,cal,val,test)] == [2880,120,200,100]
    assert len(groups([pool,cal,val,test],[3,3,2,1])) == 1200
    assert all(old[r['id']] == r for part in (pool,cal,val) for r in part)
    assert {r['id'] for r in cal} == {r['id'] for r in read(Path('runs/main/_system/calibration.jsonl'))}
    available = [r for r in read(OLD/'train.jsonl') if r['house_id'] not in {d['house_id'] for d in cal}]
    assert {r['id'] for r in pool} == {r['id'] for r in available[:2880]}
    assert Counter(r['id'] for r in train+filtered) == Counter(r['id'] for r in pool)
    derivation(pool,train)
    derivation(pool,preview)
    assert not derivation(val,tune).intersection(derivation(val,compare))
    assert len(derivation(val,tune+compare)) == 100
    assert not {r['house_id'] for r in test}.intersection(orjson.loads((META/'blocked.json').read_bytes()))
    assert quota(test) == quota(read(OLD/'test.jsonl'))
    heldout = orjson.loads((META/'holdout_manifest.json').read_bytes())
    assert heldout['heldout'] == digest(ROOT/'test.jsonl')
    assert all(heldout[k] == digest(META/name) for k,name in [('prior','prior.jsonl'),('rows','holdout.jsonl'),
                 ('blocked_sha256','blocked.json'),('candidates_sha256','candidates.json')])
    original = orjson.loads((OLD/'_system/manifest.json').read_bytes())
    assert all(digest(Path(__file__).parent/name) == h for name,h in original['code'].items())
    assert len(list((ROOT/'test').glob('*/*.png'))) == 800
    with mp.Pool(len(CPUS),pin,(CPUS,)) as workers:
        fresh = workers.map(check,[(ROOT,'test',r) for r in test])
    assert fresh == read(META/'holdout.jsonl')
    all_rows = prior+fresh
    assert len({r['layout'] for r in all_rows}) == len({r['house'] for r in all_rows}) == 1600
    assert len({r['camera'] for r in all_rows}) == 4000
    assert len({h for r in all_rows for h in r['rgb']}) == 8000
    split = {r['id']:name for name in ('pool','calibration','validation') for r in parts[name]}
    near = list(near_metrics(all_rows,split))
    write(META/'prior_near.json',near)
    key.update({r['id']:r for r in fresh})
    tables = {name:summary([key[r['id']] for r in rows]) for name,rows in parts.items() if name!='filtered'}
    ordered = sorted(pool,key=lambda r:r['mask_fraction'])
    examples = [ordered[0],ordered[-1],*random.Random(SEED).sample(sorted(pool,key=lambda r:r['id']),4)]
    result = dict(validated=True, pairs=len(all_rows),unique_houses=1600,unique_layouts=1600,unique_cameras=4000,
                  unique_rgb=8000, holdout_clashes=0, prior_near=len(near),
                  max_floor_m=max(r['floor_error_m'] for r in all_rows),
                  max_background_mm=max(r['bg_max_mm'] for r in all_rows),
                  background_validity_changes=sum(r['validity_changes'] for r in all_rows),
                  near_evidence=digest(META/'prior_near.json'), examples=[r['id'] for r in examples],
                  indices={s:digest(ROOT/(s+'.jsonl')) for s in names}, summaries=tables,
                  rejected=Counter(r['reason'] for r in filtered),
                  code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
    write(META/'split_audit.json',result)
    print(result,flush=True)


if __name__ == '__main__':
    report()
