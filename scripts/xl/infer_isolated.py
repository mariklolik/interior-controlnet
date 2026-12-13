import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def stage_batch(rows, work):
    if not rows:
        raise ValueError('Empty batch')
    batch = []
    shutil.copyfile(rows[0]['checkpoint'], work/'adapter.safetensors')
    for i, row in enumerate(rows):
        job = {key:row[key] for key in ('prompt','negative','seed','scale')}
        job['checkpoint'] = 'adapter.safetensors'
        for key in ('x','mask'):
            job[key] = f'{i}_{key}.png'
            shutil.copyfile(row[key],work/job[key])
        batch.append(job)
    (work/'batch.json').write_text(json.dumps(batch))


def sealed(dry_run):
    from landlock import FSAccess, Ruleset
    allow = Ruleset(FSAccess.READ_FILE | FSAccess.READ_DIR)
    allow.allow('.',sys.prefix,'/usr','/etc','/dev','/proc','/sys','/run')
    allow.apply()
    root = Path(os.environ.pop('SOURCE_PROJECT'))
    for probe in ('data/xl01/train.jsonl','data/front_v2/independent01/validation.jsonl',
                  'reports/xl01/_system/queue','data/front_v2/independent01/validation'):
        try:
            if (root/probe).is_dir():
                os.listdir(root/probe)
            else:
                (root/probe).open('rb').close()
        except PermissionError:
            continue
        raise RuntimeError(f'Unrestricted project access to {probe}')
    from scripts.xl.infer import Engine
    from scripts.xl.model import sha
    jobs = json.loads(Path('batch.json').read_text())
    proof = dict(denied=4, checkpoint=sha('adapter.safetensors'), count=len(jobs))
    Path('restricted.json').write_text(json.dumps(proof))
    if not dry_run:
        for i,image in enumerate(Engine().batch(jobs)):
            image.save(f'{i}_raw.png',compress_level=2)


def run(tag, dry_run):
    from scripts.xl.inputs import home, system, read
    from scripts.xl.model import REPORT, sha
    from scripts.xl.jobs import save
    from scripts.xl.plan import blend
    from PIL import Image
    import numpy as np

    if not tag:
        tag = json.loads((system/'best.json').read_text())['tag']
    folder = system/'queue'/tag
    path = next(p for p in sorted(folder.glob('*.done')) if any(r['status']=='ok' for r in read(p)))
    rows = [r for r in read(path) if r['status']=='ok']
    first = next(r for r in read(home/'tune_plans.jsonl')[:12] if not r['reason'])
    assert rows[0]['id']==first['id'] and rows[0]['batch']==len(rows)
    for r in rows:
        assert r['mode']=='A' and r['weights']==sha(r['checkpoint']) and r['raw_sha256']==sha(r['raw'])
        assert r['input_sha256']==sha(r['x']) and r['mask_sha256']==sha(r['mask'])
    dest = REPORT/'isolated'/tag
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as work:
        work = Path(work).resolve()
        stage_batch(rows,work)
        (work/'scripts/xl').mkdir(parents=True)
        for f in ('model.py','infer.py','infer_isolated.py'):
            shutil.copyfile(Path('scripts/xl')/f,work/'scripts/xl'/f)
        for line in (REPORT/'hash.sha256').read_text().splitlines():
            p = Path(line.split()[1])
            if p.parts[1]=='xl':
                (work/p).parent.mkdir(parents=True,exist_ok=True)
                os.link(p,work/p)
        env = dict(os.environ,HOME=str(work),TMPDIR=str(work),SOURCE_PROJECT=str(Path.cwd()),
                   PYTHONPATH=str((REPORT/'isolator').resolve()),HF_HUB_OFFLINE='1')
        args = [sys.executable,'-m','scripts.xl.infer_isolated','--child']
        subprocess.run(args + (['--dry-run'] if dry_run else []),check=True,cwd=work,env=env)
        proof = json.loads((work/'restricted.json').read_text())
        assert proof['checkpoint']==rows[0]['weights']
        if dry_run:
            print(proof)
            return
        records = []
        for i,r in enumerate(rows):
            raw = work/f'{i}_raw.png'
            out = work/f'{i}_out.png'
            final = blend(np.asarray(Image.open(r['x']).convert('RGB')),np.array(Image.open(raw)),
                          np.asarray(Image.open(r['mask']))>0)
            save(Image.fromarray(final),out)
            result = dict(id=r['id'],seed=r['seed'],scale=r['scale'],raw=sha(raw),out=sha(out),
                          raw_equal=sha(raw)==r['raw_sha256'],out_equal=sha(out)==r['sha256'])
            records.append(result)
            for p in raw,out:
                shutil.copyfile(p,dest/p.name)
        proof.update(rows=records)
        (dest/'verification.json').write_text(json.dumps(proof,indent=2))
        print(proof,flush=True)
        assert all(r['raw_equal'] and r['out_equal'] for r in records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--child',action='store_true')
    args = parser.parse_args()
    if args.child:
        sealed(args.dry_run)
    else:
        run(args.tag,args.dry_run)
