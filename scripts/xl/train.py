import argparse
import json
import math
import time
from pathlib import Path

import diffusers
import torch
from diffusers import DDPMScheduler
from diffusers.optimization import get_cosine_schedule_with_warmup
from safetensors.torch import save_file

from .model import Model, REPORT, MODELS, sha
from .training_data import training_data, atomic


def losses(pred, target, mask, valid=None):
    e = (pred.float()-target.float()).square().mean(1,keepdim=True)
    valid = torch.ones_like(mask) if valid is None else valid

    def mean(region):
        n = region.sum((1,2,3))
        if (n == 0).any():
            raise ValueError('Empty loss region')
        return ((e * region).sum((1,2,3)) / n).mean()

    inside, outside = mean(mask*valid), mean((1-mask)*valid)
    return dict(inside=inside, outside=outside, weighted=inside+.1*outside, mse=mean(valid))


def batches(n, seed):
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    order += order[:(-n)%8]
    return [order[i:i+8] for i in range(0,n,8)]


def checkpoints(n, epochs):
    return [math.ceil(n*i/2) for i in range(1,2*epochs+1)]


def log(path, **record):
    line = json.dumps(record,allow_nan=False)
    print(line,flush=True)
    with path.open('a') as f:
        print(line,file=f)


def write(path, **record):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(record,indent=2))
    tmp.replace(path)


class Trainer:
    def __init__(self,args):
        self.args = args
        torch.manual_seed(args.seed)
        self.model = model = Model()
        self.rows, self.ds, self.text, digest = training_data(model,args.manifest,args.pilot)
        self.ddpm = DDPMScheduler.from_config(model.pipe.scheduler.config)
        torch.manual_seed(args.seed)
        model.add_lora()
        self.opts = model.params
        self.frozen = [(p,p._version) for p in model.unet.parameters() if not p.requires_grad]
        self.opt = torch.optim.AdamW(self.opts.values(),lr=5e-5,weight_decay=.01,fused=True)
        self.n = math.ceil(len(self.rows)/8)
        self.total = args.pilot or self.n*args.epochs
        self.checks = [self.total//2,self.total] if args.pilot else checkpoints(self.n,args.epochs)
        self.sched = get_cosine_schedule_with_warmup(self.opt, math.ceil(.05*self.total), self.total)
        self.step = self.bad = 0
        self.out = REPORT / args.name
        self.directory = MODELS / args.name
        for path in (self.out,self.directory):
            path.mkdir(exist_ok=True,parents=True)
        self.history = self.out/'history.jsonl'
        self.config = dict(seed=args.seed, batch=8, micro=args.micro, total=self.total,
                           data=digest, loss=args.loss, prediction_type=self.ddpm.config.prediction_type)
        if args.resume:
            self.resume(args.resume)
        elif self.history.exists():
            raise FileExistsError('Specify --resume or change --name')
        self.initial = {k:v.detach().clone() for k,v in self.opts.items()}
        log(self.out/'config.jsonl',**self.config, params=sum(p.numel() for p in self.opts.values()),
            n=len(self.rows), gpu=torch.cuda.get_device_name(), torch=torch.__version__, diffusers=diffusers.__version__,
            checks=self.checks, scale=model.vae.config.scaling_factor, resume=self.step,
            attention=type(next(iter(model.unet.attn_processors.values()))).__name__)

    def forward(self,indices,mode='',generator=None):
        y, x, mask, ids, prompts = [a[indices] for a in self.ds]
        if mode=='room':
            x = x.roll(1,dims=0)
        elif mode=='mask':
            mask = mask.roll(1,dims=0)
        if generator is None:
            prompts = prompts.masked_fill(torch.rand(len(y),device='cuda') < .1,0)
        text, pooled = [a[prompts] for a in self.text]
        noise = torch.randn(y.shape,device='cuda',generator=generator)
        t = torch.randint(self.ddpm.config.num_train_timesteps,(len(y),),device='cuda',generator=generator)
        z = self.ddpm.add_noise(y,noise,t)
        if self.ddpm.config.prediction_type=='epsilon':
            target = noise
        elif self.ddpm.config.prediction_type=='v_prediction':
            target = self.ddpm.get_velocity(y,noise,t)
        else:
            raise ValueError(self.ddpm.config.prediction_type)
        pred = self.model.predict(z,mask,x,t,text,pooled,ids)
        return losses(pred,target,mask), pred

    @torch.no_grad()
    def probe(self,mode='matched'):
        self.model.unet.eval()
        generator = torch.Generator(device='cuda').manual_seed(self.args.seed+1)
        values, preds = [], []
        for i in range(0,16,4):
            scores, pred = self.forward(slice(i,i+4),mode,generator)
            values.append(scores)
            preds.append(pred)
        log(self.out/'probe.jsonl',step=self.step,mode=mode,
            **{k:torch.stack([v[k] for v in values]).mean().item() for k in scores})
        return torch.cat(preds).cpu()

    def update(self,indices):
        self.model.unet.train()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        self.opt.zero_grad(set_to_none=True)
        m = self.args.micro
        stats = []
        for i in range(0,8,m):
            scores, _ = self.forward(indices[i:i+m])
            (scores[self.args.loss] * m/8).backward()
            stats.append({k:v.detach() for k,v in scores.items()})
        norm = torch.nn.utils.clip_grad_norm_(self.opts.values(),1.,error_if_nonfinite=True)
        lr = self.sched.get_last_lr()[0]
        self.opt.step()
        self.sched.step()
        self.step += 1
        if self.step==2:
            changed = [k for k,p in self.opts.items() if not torch.equal(self.initial[k],p)]
            assert changed and all(p._version==v and p.grad is None for p,v in self.frozen)
            log(self.out/'update.jsonl',changed=len(changed),frozen=len(self.frozen),step=self.step)
        torch.cuda.synchronize()
        log(self.history,step=self.step,epoch=self.step/self.n,lr=lr,grad_norm=norm.item(),batch=indices,
            seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()//2**20,
            **{k:torch.stack([v[k] for v in stats]).mean().item() for k in scores})

    def save(self,k):
        checkpoint = self.directory/f'check-{k}.safetensors'
        tmp = checkpoint.with_suffix('.partial')
        save_file({n:p.detach().contiguous() for n,p in self.opts.items()}, str(tmp))
        tmp.replace(checkpoint)
        digest = sha(checkpoint)
        atomic(self.directory/f'check-{k}.pt',dict(config=self.config,step=self.step,bad=self.bad,sha256=digest,
               optimizer=self.opt.state_dict(),scheduler=self.sched.state_dict(),
               cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()))
        write(self.out/f'check-{k}.ready.json',step=self.step,checkpoint=str(checkpoint),sha256=digest)

    def resume(self,k):
        state = torch.load(self.directory/f'check-{k}.pt',map_location='cpu',weights_only=True)
        path = self.directory/f'check-{k}.safetensors'
        if state['config']!=self.config or state['sha256']!=sha(path):
            raise ValueError('Incompatible checkpoint')
        self.model.adapter(path)
        self.opt.load_state_dict(state['optimizer'])
        self.sched.load_state_dict(state['scheduler'])
        self.step,self.bad = state['step'],state['bad']
        torch.set_rng_state(state['cpu'])
        torch.cuda.set_rng_state(state['gpu'])

    def pause(self,k):
        if not self.args.pause:
            return False
        path = self.out/f'check-{k}.decision.json'
        while not path.exists():
            time.sleep(2)
        decision = json.loads(path.read_text())
        if not isinstance(decision['deteriorated'],bool):
            raise ValueError('Expected boolean decision')
        self.bad = self.bad+1 if decision['deteriorated'] else 0
        log(self.out/'decisions.jsonl',check=k,streak=self.bad,decision=decision)
        return self.bad>=2

    def run(self):
        if self.args.pilot and not self.step:
            self.probe()
        if self.args.pilot and self.args.resume:
            ref = torch.load(self.out/f'prediction-{self.args.resume}.pt',weights_only=True)
            actual = self.probe('reload')
            delta = (actual-ref).abs().max().item()
            log(self.out/'reload.jsonl',step=self.step,max_abs=delta,atol=1e-5)
            torch.testing.assert_close(actual,ref,rtol=0,atol=1e-5)
        if self.args.resume and self.pause(self.args.resume):
            return
        while self.step < self.total:
            epoch = self.step//self.n
            order = batches(len(self.rows),self.args.seed+epoch)
            for indices in order[self.step%self.n:]:
                self.update(indices)
                if self.step in self.checks:
                    k = self.checks.index(self.step)+1
                    if self.args.pilot:
                        pred = self.probe()
                        atomic(self.out/f'prediction-{k}.pt',pred)
                        for mode in ('room','mask'):
                            swapped = self.probe(mode)
                            log(self.out/'swaps.jsonl',mode=mode,step=self.step,mae=(pred-swapped).abs().mean().item())
                    self.save(k)
                    if self.args.stop_at == k or self.pause(k):
                        return
                if self.step == self.total:
                    break


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest',type=Path,default=Path('data/xl01/train.jsonl'))
    parser.add_argument('--name',required=True)
    parser.add_argument('--micro',type=int,choices=(1,2,4,8),default=4)
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--seed',type=int,default=17)
    parser.add_argument('--pilot',type=int,default=0)
    parser.add_argument('--loss',choices=('weighted','mse'),default='weighted')
    parser.add_argument('--resume',type=int)
    parser.add_argument('--stop-at',type=int)
    parser.add_argument('--pause',action='store_true')
    Trainer(parser.parse_args()).run()
