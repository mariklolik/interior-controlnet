import json
import time

import cv2
import numpy as np
import torch
from PIL import Image

from .infer import Engine
from .inputs import negative
from .model import REPORT, read

out = REPORT / 'inference'
out.mkdir(parents=True, exist_ok=True)
jobs = []
for line in open('data/xl01/train.jsonl').readlines()[:4]:
    row = json.loads(line)
    jobs.append(dict(x=row['x'], mask=row['mask'], prompt=row['prompt'], negative=negative, seed=17))
engine = Engine()
record = []
engine.unet.register_forward_hook(lambda m, args, result:record.append(result.sample.float().clone()))
for mode in ('A','Zero','B','C','D'):
    if mode != 'A':
        for job in jobs:
            gray = np.asarray(read(job['x'], 'L'))
            job['depth'] = Image.fromarray(gray) if mode != 'C' else None
            job['canny'] = Image.fromarray(cv2.Canny(gray,50,100)) if mode != 'B' else None
            job['depth_weight'] = job['canny_weight'] = 0. if mode == 'Zero' else .4
    record.clear()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    images = engine.batch(jobs)
    seconds = (time.perf_counter()-start)/len(jobs)
    if mode == 'A':
        baseline = record[0]
        rgb = np.array(images[0])
    diff = (record[0]-baseline).abs().max().item()
    if mode == 'Zero':
        assert diff <= 1e-5 and np.array_equal(rgb, np.array(images[0]))
    elif mode != 'A':
        assert diff > 1e-5
    for i, image in enumerate(images):
        image.save(out / f'{mode}-{i}.png')
    print(json.dumps(dict(mode=mode, batch=len(jobs), steps=len(record), seconds=seconds,
                          peak_mib=torch.cuda.max_memory_allocated()//2**20, noise_max_abs=diff)), flush=True)
