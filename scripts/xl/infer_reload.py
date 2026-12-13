import argparse
import json

import numpy as np
import torch

from .infer import Engine
from .inputs import negative
from .model import MODELS, REPORT, read, sha

parser = argparse.ArgumentParser()
parser.add_argument('--name', default='pilot')
parser.add_argument('--check', type=int, default=2)
parser.add_argument('--verify', action='store_true')
args = parser.parse_args()
checkpoint = MODELS / args.name / f'check-{args.check}.safetensors'
folder = REPORT / args.name / f'images-{args.check}'
folder.mkdir(exist_ok=True,parents=True)
jobs = []
for line in open('data/xl01/train.jsonl').readlines()[:4]:
    row = json.loads(line)
    jobs.append(dict(x=row['x'], mask=row['mask'], prompt=row['prompt'], negative=negative, seed=17,
                     checkpoint=checkpoint))
model = Engine()
record = []
model.unet.register_forward_hook(lambda m, args, result:record.append(result.sample.float().cpu()))
images = model.batch(jobs)
noise = torch.stack(record)
if args.verify:
    reference = torch.load(folder/'noise.pt',weights_only=True)
    torch.testing.assert_close(noise,reference,rtol=0,atol=1e-5)
    for i, image in enumerate(images):
        assert np.array_equal(image,read(folder/f'{i}.png'))
    print(json.dumps(dict(max_abs=(noise-reference).abs().max().item(), images=len(images),
                          identical=True, checkpoint=sha(checkpoint))),flush=True)
else:
    torch.save(noise,folder/'noise.pt')
    for i, image in enumerate(images):
        image.save(folder/f'{i}.png')
    zero = model.batch([dict(j,scale=0.) for j in jobs])
    for i,image in enumerate(zero):
        assert np.array_equal(image,read(REPORT/'inference'/f'A-{i}.png'))
    print(json.dumps(dict(zero_equal=True,images=len(zero),
                          mae=np.abs(np.stack(zero).astype(float)-np.stack(images)).mean())),flush=True)
