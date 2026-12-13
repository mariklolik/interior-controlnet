from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from diffusers import ControlNetModel
from torch.nn.functional import interpolate

from .model import DTYPE, Geometry, Model, read, tensor

Source = str | Path | Image.Image


@dataclass
class Job:
    x: Source
    mask: Source
    prompt: str
    negative: str
    seed: int
    steps: int = 25
    cfg: float = 6.
    strength: float = .95
    depth: Source | None = None
    canny: Source | None = None
    depth_weight: float = .4
    canny_weight: float = .4
    start: float = 0.
    end: float = 1.
    checkpoint: str | Path | None = None
    scale: float = 1.

    def settings(self):
        return (self.steps, self.cfg, self.strength, self.depth is None, self.canny is None,
                self.depth_weight, self.canny_weight, self.start, self.end, self.checkpoint, self.scale)


class Engine(Model):
    def __init__(self):
        super().__init__()
        self.controls = {}

    def __call__(self, *args, **kwargs):
        return self.generate([Job(*args, **kwargs)])[0]

    def batch(self, requests):
        return self.generate([Job(**r) for r in requests])

    def control(self, name):
        if name not in self.controls:
            net = ControlNetModel.from_pretrained('weights/xl_' + name, variant='fp16', torch_dtype=DTYPE)
            assert net.config.in_channels == 4
            self.controls[name] = net.requires_grad_(False).eval().cuda()
        return self.controls[name]

    @torch.no_grad()
    def generate(self, jobs):
        args = jobs[0]
        if any(j.settings() != args.settings() for j in jobs):
            raise ValueError('Batch settings must match')
        if not 0 <= args.start < args.end <= 1 or not 1 <= int(args.steps * args.strength) <= args.steps:
            raise ValueError('Invalid conditioning interval or strength')
        self.adapter(args.checkpoint, args.scale)
        images = [read(j.x) for j in jobs]
        shapes = [Geometry(image.size) for image in images]
        if len(set(s.canvas for s in shapes)) != 1:
            raise ValueError('Batch requires matched canvas sizes')
        x = tensor([s.fit(im) for s, im in zip(shapes, images)]) * 2 - 1
        mask = torch.tensor(np.stack([s.mask(j.mask) for s, j in zip(shapes, jobs)]), device='cuda')[:,None]
        z, masked = self.encode(torch.cat((x, x*(1-mask)))).chunk(2)
        mask = interpolate(mask, z.shape[-2:], mode='nearest')
        ids = torch.tensor([s.time_ids for s in shapes], device='cuda', dtype=DTYPE)
        text, pooled = self.text([j.negative for j in jobs]+[j.prompt for j in jobs])
        controls = []
        for name, weight in [('depth', args.depth_weight), ('canny', args.canny_weight)]:
            if getattr(args, name) is not None:
                method = Image.Resampling.BILINEAR if name == 'depth' else Image.Resampling.NEAREST
                cond = tensor([s.fit(read(getattr(j, name)), method) for s,j in zip(shapes, jobs)])
                controls.append((self.control(name), cond.repeat(2,1,1,1), float(weight)))
        noise = torch.stack([torch.randn(z.shape[1:], device='cuda',
                             generator=torch.Generator('cuda').manual_seed(int(j.seed))) for j in jobs])
        scheduler = self.pipe.scheduler
        scheduler.set_timesteps(args.steps, device='cuda')
        ts, n = self.pipe.get_timesteps(args.steps, args.strength, 'cuda')
        z = scheduler.add_noise(z, noise, ts[:1]) if args.strength < 1 else noise * scheduler.init_noise_sigma
        pair = mask.repeat(2,1,1,1), masked.repeat(2,1,1,1)
        ids = ids.repeat(2,1)
        for i,t in enumerate(ts):
            noisy = scheduler.scale_model_input(z.repeat(2,1,1,1), t)
            active = controls if args.start <= i/n and (i+1)/n <= args.end else ()
            pred = self.predict(noisy, *pair, t, text, pooled, ids, active)
            neg, pos = pred.chunk(2)
            z = scheduler.step(neg + args.cfg*(pos-neg), t, z).prev_sample
        return [s.restore(out) for s,out in zip(shapes,self.decode(z),strict=True)]
