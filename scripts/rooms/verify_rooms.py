from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

from PIL import Image
from jsonschema import Draft202012Validator

from batch import write
from screen import schema,status


def check_photo(path,digest,size):
    assert not path.is_symlink() and path.stat().st_mode&0o077==0
    assert sha256(path.read_bytes()).hexdigest()==digest
    with Image.open(path) as im:
        im.load()
        assert im.format=='PNG' and im.mode=='RGB' and list(im.size)==size and not im.getexif()
        return digest,sha256(im.tobytes()).hexdigest()


def verify(root):
    system=root/'_system'
    manifest=json.loads((system/'manifest.json').read_text())
    rows=json.loads((system/'registry_final.json').read_text())
    ids={r['sample_id']:r for r in rows}
    assert len(rows)==len(ids)==manifest['count']==sum(manifest['statuses'].values())
    assert len({r['source']['image_id'] for r in rows})==len(rows)
    assert Counter(r['final'] for r in rows)==manifest['statuses']
    assert all(sha256(Path(p).read_bytes()).hexdigest()==h for p,h in manifest['checksums'].items())
    assert all(p.stat().st_mode&0o077==0 for p in (root,system,root/'images'))
    validator=Draft202012Validator(schema)
    for r in rows:
        if 'result' in r:
            validator.validate(r['result'])
            assert status(r['result'])==r['status']
        if r['final']=='duplicate':
            assert r['duplicate_of'] in ids and r['sample_id']!=r['duplicate_of']
            if r['status']=='duplicate':
                assert ids[r['duplicate_of']]['input_sha256']==r['input_sha256']
    files=manifest['files']
    assert {r['sample_id'] for r in rows if r['final']=='accept'}==set(files)
    assert {p.name for p in (root/'images').iterdir()}=={k+'.png' for k in files}
    def check(sid):
        row=ids[sid]
        second=json.loads((system/'judge/checked'/(sid+'.json')).read_text())
        validator.validate(second['result'])
        assert row['status']==status(second['result'])=='accept'
        assert files[sid]['path']=='images/'+sid+'.png'
        assert row['input_sha256']==files[sid]['sha256']==second['input_sha256']
        return check_photo(root/files[sid]['path'],row['input_sha256'],row['size'])
    with ThreadPoolExecutor(12) as pool:
        verified=list(pool.map(check,files))
    assert len({v for v,_ in verified})==len({v for _,v in verified})==len(files)==manifest['kept']
    report=dict(ok=True,inputs=len(rows),kept=len(files),unique_pixels=len(files),exif=0,
                statuses=manifest['statuses'],verified_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                manifest_sha256=sha256((system/'manifest.json').read_bytes()).hexdigest())
    write(system/'validation.json',report)
    print(report)


if __name__=='__main__':
    verify(Path(sys.argv[1]))
