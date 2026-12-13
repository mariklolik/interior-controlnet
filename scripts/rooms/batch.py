from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from hashlib import sha256
import fcntl
import hmac
import io
import json
import os
from pathlib import Path
import secrets
import sys
import time
import tempfile

import cv2
import numpy as np
from PIL import Image,ImageOps
import requests

from screen import classify as predict,prompts,settings

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'front'))
from validate import fingerprint,save
sys.path.pop(0)

cv2.setNumThreads(1)


def delay(value,attempt):
    if value:
        try:
            return max(0,int(value) if value.isdigit() else parsedate_to_datetime(value).timestamp()-time.time())
        except (ValueError,TypeError,OverflowError):
            pass
    return 2**attempt


def download(row):
    number=int(row['image_id'])
    url=f'https://{number%100:02d}.img.avito.st/640x480/{number}.jpg'
    if number<=0 or row['image_url']!=url:
        raise ValueError('source')
    with requests.Session() as session:
        for i in range(3):
            retry=None
            try:
                with session.get(url,timeout=(5,20),stream=True,allow_redirects=False) as response:
                    if response.status_code==200:
                        if not response.headers.get('Content-Type','').lower().startswith('image/'):
                            raise ValueError('content_type')
                        data=bytearray()
                        for part in response.iter_content(65536):
                            data.extend(part)
                            if len(data)>10000000:
                                raise ValueError('size')
                        return bytes(data)
                    if response.status_code not in (408,429,500,502,503,504) or i==2:
                        raise ValueError(f'http_{response.status_code}')
                    retry=response.headers.get('Retry-After')
            except (requests.Timeout,requests.ConnectionError):
                if i==2:
                    raise
            time.sleep(delay(retry,i))


def prepare(row):
    try:
        raw=download(row)
        with Image.open(io.BytesIO(raw)) as im:
            if im.width*im.height>8000000 or min(im.size)<32 or getattr(im,'n_frames',1)!=1:
                raise ValueError('dimensions')
            rgb=ImageOps.exif_transpose(im).convert('RGB')
            rgb.info.clear()
            buf=io.BytesIO()
            rgb.save(buf,format='PNG')
            png=buf.getvalue()
            meta=dict(raw_sha256=sha256(raw).hexdigest(),input_sha256=sha256(png).hexdigest(),
                      size=list(rgb.size),phash=fingerprint(cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2BGR)))
            return meta,png
    except Exception as exc:
        reason=str(exc) if type(exc)==ValueError and str(exc).startswith('http_') else type(exc).__name__
        return dict(status='error',reason=reason,stage='download'),None


def write(path,value):
    save(path,json.dumps(value,ensure_ascii=False).encode())


def process(root,samples,port,revision,workers=4,inflight=8,prior=None):
    os.umask(0o077)
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    root.chmod(0o700)
    system=root/'_system'
    registry=system/'registry'
    cache=system/'temporary'
    for folder in [registry,cache]:
        folder.mkdir(parents=True,exist_ok=True,mode=0o700)
    if not revision or not 1<=workers<=8 or not 0<len(samples)<=30000 or len({int(s['image_id']) for s in samples})!=len(samples):
        raise ValueError('batch')
    with (system/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        inputs=system/'inputs.json'
        old=json.loads(inputs.read_text()) if inputs.exists() else []
        if samples[:len(old)]!=old or (root/'images').exists():
            raise ValueError('resume with the same ordered prefix')
        if len(samples)>max(1000,((len(old)//1000)+1)*1000):
            raise ValueError('batch size')
        key=system/'key'
        if not key.exists():
            save(key,secrets.token_bytes(32))
        secret=key.read_bytes()
        config=dict(revision=revision,prompts=prompts,settings=settings,
                    client=sha256(Path(__file__).with_name('screen.py').read_bytes()).hexdigest())
        version=sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
        cfg=system/'model.json'
        if cfg.exists() and json.loads(cfg.read_text())!=config:
            raise ValueError('model changed')
        write(cfg,config)
        write(inputs,samples)
        rows=list(prior or [])
        if [r['source'] for r in rows]!=samples[:len(rows)] or any(r['version']!=version for r in rows):
            raise ValueError('previous batch')
        hashes={r['input_sha256']:r['sample_id'] for r in rows if 'input_sha256' in r and 'duplicate_of' not in r}
        def persist(row):
            write(registry/(row['sample_id']+'.json'),row)
        from itertools import cycle
        endpoints=cycle(port if isinstance(port,list) else [port])
        def classify(row,png):
            result=predict(png,next(endpoints))
            if result.get('input_sha256',row['input_sha256'])!=row['input_sha256']:
                raise ValueError('input changed')
            result.pop('raw_sha256',None)
            result.pop('size',None)
            row.update(result)
            persist(row)
        with ThreadPoolExecutor(workers) as pool,ThreadPoolExecutor(inflight) as inference:
            pending=[]
            for start in range(len(rows),len(samples),32):
                jobs=[]
                for s in samples[start:start+32]:
                    sid=hmac.digest(secret,str(s['image_id']).encode(),'sha256').hex()[:32]
                    path=registry/(sid+'.json')
                    if path.exists():
                        old=json.loads(path.read_text())
                        if old['source']!=s or old['version']!=version:
                            raise ValueError('input mismatch')
                        jobs.append((old,None))
                    else:
                        jobs.append((dict(sample_id=sid,source=s,version=version),pool.submit(prepare,s)))
                for row,job in jobs:
                    rows.append(row)
                    sid=row['sample_id']
                    if job:
                        info,png=job.result()
                        row.update(info)
                    if 'input_sha256' not in row:
                        persist(row)
                        continue
                    digest=row['input_sha256']
                    original=hashes.setdefault(digest,sid)
                    if original!=sid:
                        row.update(status='duplicate',duplicate_of=original)
                        persist(row)
                    elif job:
                        save(cache/(sid+'.png'),png)
                        if len(pending)>=2*inflight:
                            pending.pop(0).result()
                        pending.append(inference.submit(classify,row,png))
            for task in pending:
                task.result()
        return rows


def review_pairs(rows,radius=6):
    groups={}
    for row in rows:
        if 'phash' not in row or row.get('duplicate_of'):
            continue
        value=row['phash']
        keys=[(i,(value>>(9*i))&511) for i in range(7)]
        seen=set()
        for key in keys:
            for other in groups.setdefault(key,[]):
                sid=other['sample_id']
                dist=(value^other['phash']).bit_count()
                if sid not in seen and dist<=radius:
                    yield sid,row['sample_id'],dist
                    seen.add(sid)
            groups[key].append(row)


def finalize(root,rows,decisions):
    system=root/'_system'
    if (root/'images').exists():
        raise FileExistsError('images')
    if [r['source'] for r in rows]!=json.loads((system/'inputs.json').read_text()):
        raise ValueError('missing rows')
    if any(r['status'] in ['accept','review'] and r['sample_id'] not in decisions for r in rows):
        raise ValueError('visual review incomplete')
    stage=Path(tempfile.mkdtemp(dir=system))
    files={}
    for r in rows:
        sid=r['sample_id']
        if sid not in decisions:
            continue
        decision=decisions[sid]
        if not decision.get('reason') or decision['action'] not in ['keep','exclude','duplicate']:
            raise ValueError('review')
        r['visual']=decision
        if decision['action']=='keep':
            if r['status'] not in ['accept','review']:
                raise ValueError('invalid status')
            png=(system/'temporary'/(sid+'.png')).read_bytes()
            assert sha256(png).hexdigest()==r['input_sha256']
            path=stage/(sid+'.png')
            save(path,png)
            with Image.open(path) as im:
                im.load()
                assert list(im.size)==r['size'] and not im.getexif()
            files[sid]=dict(path='images/'+path.name,sha256=sha256(path.read_bytes()).hexdigest())
    for review in decisions.values():
        if review['action']=='duplicate' and review.get('duplicate_of') not in files:
            raise ValueError('missing original')
    assert len({f['sha256'] for f in files.values()})==len(files)
    final=Counter(r.get('visual',{}).get('action',r['status']) for r in rows)
    manifest=dict(count=len(rows),statuses=final,kept=len(files),files=files,
                  downloaded=sum('raw_sha256' in r for r in rows),classified=sum('result' in r for r in rows))
    assert final['keep']==len(files) and sum(final.values())==len(rows)
    write(system/'reviewed.json',rows)
    write(system/'manifest.json',manifest)
    stage.rename(root/'images')
    return manifest
