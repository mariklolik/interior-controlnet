import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import data
from .model import Editor, image_tensor

MODES = {'A': (), 'B': ('depth',), 'C': ('canny',), 'D': ('depth', 'canny')}


def completed(stamp, key):
    if not stamp or stamp.get('key') != key or 'error' in stamp:
        return False
    path = Path(stamp['path'])
    return path.is_file() and stamp.get('sha256') == data.sha(path)


def key_of(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def maps_for(editor, names, images, rows, oracle):
    maps = {}
    if 'depth' in names:
        maps['depth'] = ([data.oracle(data.resolve(r['depth_x'])) for r in rows] if oracle
                         else [editor.depth(x) for x in images])
    if 'canny' in names:
        maps['canny'] = [data.canny(x) for x in images]
    return {k:image_tensor([np.repeat(a[..., None], 3, axis=-1) for a in v]) for k,v in maps.items()}


def load(checkpoint, names):
    editor = Editor(bool(checkpoint))
    if checkpoint:
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        if state['revisions'] != data.REVISIONS:
            raise ValueError('Weight revision mismatch')
        editor.restore(state['params'])
    editor.load_controls(names)
    return editor


def tasks(args, rows, cfg, old):
    for seed in args.seeds:
        for mode in args.modes:
            jobs = []
            for row in rows:
                path = data.ROOT / args.stage / str(row['id']) / str(seed) / f'{mode}.png'
                key = key_of(dict(cfg=cfg, seed=seed, mode=mode, id=row['id']))
                stamp = old.get(str(path))
                if not completed(stamp, key):
                    jobs.append(dict(key=key, path=str(path), seed=seed, mode=mode, id=row['id']))
                else:
                    jobs.append(None)
            if any(jobs):
                yield seed, mode, jobs


@torch.no_grad()
def run(args):
    torch.manual_seed(17)
    rows = data.inputs(args.manifest, args.oracle)
    if not rows or len(set(r['id'] for r in rows)) != len(rows):
        raise ValueError('Empty manifest or duplicate ids')
    names = {name for mode in args.modes for name in MODES[mode]}
    scales = dict(depth=args.depth, canny=args.canny)
    cfg = dict(revisions=data.REVISIONS, checkpoint=data.sha(args.checkpoint) if args.checkpoint else None,
               inputs=key_of(rows), scales=scales, steps=args.steps, batch=args.batch, guidance=1.,
               strength=None if args.checkpoint else args.strength, oracle=args.oracle)
    work = data.WORK / 'generation' / args.stage
    work.mkdir(parents=True, exist_ok=True)
    logfile = work / 'records.jsonl'
    old = {r['path']:r for r in data.records(logfile)} if logfile.exists() else {}
    if any('error' not in stamp and stamp['config'] != key_of(cfg) for stamp in old.values()):
        raise ValueError('Stage has different parameters')
    (work / 'config.json').write_text(json.dumps(cfg, indent=2))
    editor = None
    failed = 0
    for i in range(0, len(rows), args.batch):
        batch = rows[i:i+args.batch]
        todo = list(tasks(args, batch, cfg, old))
        if not todo:
            continue
        if editor is None:
            editor = load(args.checkpoint, names)
        torch.cuda.synchronize()
        start = time.perf_counter()
        images = [data.rgb(data.resolve(row['x'])) for row in batch]
        text = editor.text([r['instruction'] for r in batch])
        x = editor.encode(images)
        maps = maps_for(editor, names, images, batch, args.oracle)
        torch.cuda.synchronize()
        preprocess = (time.perf_counter() - start) / len(batch)
        for seed, mode, jobs in todo:
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            try:
                noise = torch.randn((1,*x.shape[1:]), generator=torch.Generator(device='cuda').manual_seed(seed),
                                    device='cuda').expand_as(x)
                controls = {k:(scales[k], maps[k]) for k in MODES[mode]}
                z = editor.sample(x, text, noise, controls, steps=args.steps, strength=args.strength)
                pixels = editor.decode(z)
                seconds = (time.perf_counter()-start) / len(batch)
                for j, (job, image) in enumerate(zip(jobs, pixels, strict=True)):
                    if job is None:
                        continue
                    path = Path(job['path'])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix('.partial')
                    Image.fromarray(image).save(tmp, format='PNG', compress_level=2)
                    tmp.replace(path)
                    data.log(logfile, **job, config=key_of(cfg), sha256=data.sha(path), seconds=seconds,
                             batch=len(batch), preprocess=preprocess, peak_mib=torch.cuda.max_memory_allocated()//2**20)
                    jobs[j] = None
            except Exception as exc:
                for job in filter(None, jobs):
                    failed += 1
                    data.log(logfile, **job, config=key_of(cfg), error=repr(exc))
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise
    if failed:
        raise RuntimeError(f'{failed} failed generations')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--stage', required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=[17])
    parser.add_argument('--modes', choices=MODES, nargs='+', default=list(MODES))
    parser.add_argument('--depth', type=float, default=.7)
    parser.add_argument('--canny', type=float, default=.7)
    parser.add_argument('--strength', type=float, default=.75)
    parser.add_argument('--oracle', action='store_true')
    parser.add_argument('--steps', type=int, default=25)
    parser.add_argument('--batch', type=int, default=8)
    run(parser.parse_args())
