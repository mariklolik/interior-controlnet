import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.nn.functional import interpolate

from .model import Geometry, REPORT, read, sha, tensor


def read_pair(row):
    x = read(row['x'])
    shape = Geometry(x.size)
    if shape.content != (1024,1024):
        raise ValueError('Training requires square X and no padding')
    return shape.fit(x), shape.fit(read(row['target'])), shape.mask(row['mask']), shape.time_ids


def atomic(path, state):
    tmp = path.with_suffix('.partial')
    torch.save(state, tmp)
    tmp.replace(path)


@torch.no_grad()
def training_data(model, manifest, pilot):
    if not manifest.stem.startswith('train'):
        raise ValueError('Expected training manifest')
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    if pilot:
        rows = rows[:16]
    if len(rows) < 16 or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Invalid training records')
    prompts = [''] + list(dict.fromkeys(r['prompt'] for r in rows))
    text, pooled = model.text(prompts)
    prompt_ids = torch.tensor([prompts.index(r['prompt']) for r in rows], device='cuda')
    start = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        paths = [r[k] for r in rows for k in ('x','target','mask')]
        digest = hashlib.sha256((sha(manifest) + sha(__file__) + sha('scripts/xl/model.py') +
                                 ''.join(pool.map(sha, paths))).encode()).hexdigest()
        path = REPORT / f'latents-{digest}.pt'
        if not path.exists():
            batches = []
            for i in range(0,len(rows),4):
                inputs, targets, masks, ids = zip(*pool.map(read_pair,rows[i:i+4]))
                mask = torch.tensor(np.stack(masks), device='cuda')[:,None]
                masked = (tensor(inputs) * 2 - 1) * (1-mask)
                fused = model.encode(torch.cat((tensor(targets)*2-1,masked)))
                y, x = fused.chunk(2)
                small = interpolate(mask, y.shape[-2:], mode='nearest')
                batches.append((y.cpu(),x.cpu(),small.cpu(),torch.tensor(ids,dtype=text.dtype)))
                if i % 64 == 0:
                    print(json.dumps(dict(cached=i+len(inputs),elapsed=time.perf_counter()-start)),flush=True)
            atomic(path, tuple(torch.cat(group) for group in zip(*batches)))
    y, x, mask, ids = (v.cuda() for v in torch.load(path, weights_only=True))
    if not (x.isfinite().all() and y.isfinite().all()):
        raise ValueError('Invalid cache')
    print(json.dumps(dict(pairs=len(rows),cache=path.name,cache_seconds=time.perf_counter()-start)),flush=True)
    return rows, (y,x,mask,ids,prompt_ids), (text,pooled), digest
