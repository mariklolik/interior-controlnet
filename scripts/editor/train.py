import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

from . import data
from .model import Editor


def atomic_save(path, obj):
    tmp = path.with_suffix('.partial')
    torch.save(obj, tmp)
    tmp.replace(path)


class Trainer:
    def __init__(self, editor):
        self.editor = editor
        self.weights = editor.parameters()
        self.optimizer = torch.optim.AdamW(self.weights.values(), lr=1e-4, fused=True)
        self.schedule = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda _: 1.)

    def save(self, path, key, epoch, step):
        atomic_save(path, dict(key=key, epoch=epoch, step=step, params=self.weights, revisions=data.REVISIONS,
                               optimizer=self.optimizer.state_dict(), schedule=self.schedule.state_dict(),
                               cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()))

    def load(self, path, key):
        state = torch.load(path, weights_only=True, map_location='cpu')
        if state['key'] != key or state['revisions'] != data.REVISIONS:
            raise ValueError('Checkpoint mismatch')
        self.editor.restore(state['params'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.schedule.load_state_dict(state['schedule'])
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state(state['gpu_rng'])
        return state['epoch'], state['step']

    def loss(self, x, y, text, generator=None):
        ddpm = self.editor.ddpm
        noise = torch.randn(y.shape, generator=generator, device='cuda')
        t = torch.randint(ddpm.config.num_train_timesteps, (len(x),), generator=generator, device='cuda')
        noisy = ddpm.add_noise(y, noise, t)
        match ddpm.config.prediction_type:
            case 'epsilon':
                target = noise
            case 'v_prediction':
                target = ddpm.get_velocity(y, noise, t)
            case 'sample':
                target = y
            case other:
                raise ValueError(other)
        return F.mse_loss(self.editor.predict(noisy, t, text, x), target)

    def step(self, x, y, text):
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        self.editor.unet.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.loss(x, y, text)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.weights.values(), 1., error_if_nonfinite=True)
        self.optimizer.step()
        self.schedule.step()
        torch.cuda.synchronize()
        return dict(loss=loss.item(), grad_norm=norm.item(), lr=self.schedule.get_last_lr()[0],
                    seconds=time.perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()//2**20)


def training_pairs(manifest):
    if not manifest.stem.startswith('train'):
        raise ValueError('Expected training manifest')
    rows = data.records(manifest)
    if not rows or len(set(r['id'] for r in rows)) != len(rows):
        raise ValueError('Empty or duplicate training pairs')
    return rows


@torch.no_grad()
def cache_latents(editor, rows, batch):
    groups = []
    prompts = list(dict.fromkeys(r['instruction'] for r in rows))
    text = editor.text(prompts)
    prompt_ids = torch.tensor([prompts.index(r['instruction']) for r in rows], device='cuda')
    start = time.perf_counter()
    folder = data.WORK / 'latents'
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i in range(0, len(rows), 256):
            paths = [data.resolve(row[k]) for row in rows[i:i+256] for k in ('x','y')]
            digest = hashlib.sha256((data.REVISIONS['sd'][1] + ':mode:scaled:fp32:' +
                                     ''.join(pool.map(data.sha, paths))).encode()).hexdigest()
            path = folder / f'{digest}.pt'
            if not path.exists():
                z = []
                for j in range(0, len(paths), 2*batch):
                    images = list(pool.map(data.rgb, paths[j:j+2*batch]))
                    z.append(editor.encode(images).cpu())
                latent = torch.cat(z).unflatten(0, (-1, 2))
                if not latent.isfinite().all():
                    raise FloatingPointError('Nonfinite latents')
                atomic_save(path, latent)
            groups.append(torch.load(path, weights_only=True).cuda())
            print(json.dumps(dict(cached=i+len(groups[-1]), seconds=time.perf_counter()-start)), flush=True)
    latents = torch.cat(groups)
    return latents[:, 0], latents[:, 1], text, prompt_ids


@torch.no_grad()
def check_fit(trainer, dataset, batch, seed):
    x, y, text, ids = dataset
    trainer.editor.unet.eval()
    out = {}
    for name, source in [('matched', x), ('swapped', x.roll(1, dims=0))]:
        generator = torch.Generator(device='cuda').manual_seed(seed)
        losses = []
        for i in range(0, len(x), batch):
            s = slice(i, i+batch)
            losses.append(trainer.loss(source[s], y[s], text[ids[s]], generator))
        out[name] = torch.stack(losses).mean().item()
    return out


def run(args):
    torch.manual_seed(args.seed)
    folder = data.WORK / args.name
    folder.mkdir(exist_ok=True, parents=True)
    logfile = folder / 'training.jsonl'
    rows = training_pairs(args.manifest)
    if args.overfit:
        rows = rows[:16]
        if len(rows) != 16:
            raise ValueError('Need 16 train rows')
    cfg = dict(manifest=data.sha(args.manifest), seed=args.seed, batch=args.batch, overfit=args.overfit,
               benchmark=args.benchmark, revisions=data.REVISIONS)
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    editor = Editor(True)
    trainer = Trainer(editor)
    dataset = cache_latents(editor, rows, args.batch)
    x, y, text, prompt_ids = dataset
    epoch, step = 0, 0
    if args.resume:
        epoch, step = trainer.load(args.resume, key)
    elif list(folder.glob('epoch-*.pt')):
        raise ValueError('Use --resume or change --name')
    data.log(logfile, key=key, n=len(x), epoch=epoch, step=step, params=sum(p.numel() for p in trainer.weights.values()),
             prediction_type=editor.ddpm.config.prediction_type, scaling=editor.vae.config.scaling_factor, **cfg)
    n = args.benchmark or args.overfit
    if args.overfit:
        data.log(logfile, step=step, **check_fit(trainer, dataset, args.batch, args.seed))
    start = time.perf_counter()
    while step < n if n else epoch < args.epochs:
        epoch += 1
        for indices in torch.randperm(len(x), device='cuda').split(args.batch):
            try:
                stats = trainer.step(x[indices], y[indices], text[prompt_ids[indices]])
            except Exception as exc:
                data.log(logfile, step=step+1, epoch=epoch, error=repr(exc))
                raise
            step += 1
            data.log(logfile, step=step, epoch=epoch, n=len(indices), elapsed=time.perf_counter()-start, **stats)
            if n and step >= n:
                break
        if not n:
            trainer.save(folder/f'epoch-{epoch}.pt', key, epoch, step)
    if args.overfit:
        data.log(logfile, step=step, **check_fit(trainer, dataset, args.batch, args.seed))
        trainer.save(folder/'overfit.pt', key, epoch, step)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--resume', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--overfit', type=int, default=0)
    group.add_argument('--benchmark', type=int, default=0)
    run(parser.parse_args())
