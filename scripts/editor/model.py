import hashlib
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from diffusers import AutoencoderKL, ControlNetModel, DDIMScheduler, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig
from transformers import CLIPTextModel, CLIPTokenizer, DPTForDepthEstimation, DPTImageProcessor

from . import data

SD = Path('weights/sd')
DTYPE = torch.bfloat16


def expand(original):
    out = nn.Conv2d(8, original.out_channels, original.kernel_size, padding=original.padding,
                    device=original.weight.device, dtype=torch.float32)
    with torch.no_grad():
        out.weight[:, :4].copy_(original.weight)
        out.weight[:, 4:].zero_()
        out.bias.copy_(original.bias)
    return out


def combine(outputs):
    parts = [[v * weight for v in (*down, mid)] for weight, (down, mid) in outputs]
    *down, mid = map(sum, zip(*parts, strict=True))
    return down, mid


def image_tensor(x):
    return torch.as_tensor(np.stack(x), device='cuda').permute(0, 3, 1, 2).float() / 255


class Editor:
    def __init__(self, paired):
        self.paired = paired
        self.ddpm = DDPMScheduler.from_pretrained(SD / 'scheduler')
        self.unet = UNet2DConditionModel.from_pretrained(SD / 'unet', torch_dtype=DTYPE)
        self.unet.requires_grad_(False)
        if paired:
            self.unet.conv_in = expand(self.unet.conv_in)
            self.unet.register_to_config(in_channels=8)
            self.unet.add_adapter(LoraConfig(
                r=16, lora_alpha=16, target_modules=['to_q', 'to_k', 'to_v', 'to_out.0']))
            self.unet.conv_in.requires_grad_(True)
            for p in self.parameters().values():
                p.data = p.data.float()
        self.unet.cuda().eval()
        self.controls = {}

    def parameters(self):
        return {k: v for k, v in self.unet.named_parameters() if v.requires_grad}

    @cached_property
    def vae(self):
        return AutoencoderKL.from_pretrained(SD / 'vae').requires_grad_(False).eval().cuda()

    def encode(self, images):
        return self.vae.encode(image_tensor(images) * 2 - 1).latent_dist.mode() * self.vae.config.scaling_factor

    def decode(self, z):
        x = self.vae.decode(z.float() / self.vae.config.scaling_factor).sample
        if not x.isfinite().all():
            raise ValueError('Nonfinite pixels')
        return (x.permute(0, 2, 3, 1) * 127.5 + 127.5).clamp(0, 255).round().byte().cpu().numpy()

    @cached_property
    def text_encoder(self):
        return CLIPTextModel.from_pretrained(SD / 'text_encoder', dtype=DTYPE).eval().requires_grad_(False).cuda()

    @cached_property
    def tokenizer(self):
        return CLIPTokenizer.from_pretrained(SD / 'tokenizer')

    def text(self, prompts):
        tokens = self.tokenizer(prompts, max_length=77, padding='max_length', truncation=True, return_tensors='pt')
        return self.text_encoder(tokens.input_ids.cuda()).last_hidden_state

    @cached_property
    def dpt(self):
        return (DPTImageProcessor.from_pretrained('weights/dpt'),
                DPTForDepthEstimation.from_pretrained('weights/dpt').eval().requires_grad_(False).cuda())

    def depth(self, x):
        key = hashlib.sha256((data.REVISIONS['dpt'][1] + ':384:bicubic512:minmax8').encode() + x.tobytes())
        path = data.WORK / 'dpt' / f'{key.hexdigest()}.png'
        if path.exists():
            with Image.open(path) as image:
                return np.array(image)
        processor, net = self.dpt
        depth = net(processor(images=x, return_tensors='pt').pixel_values.cuda()).predicted_depth
        pixels = F.interpolate(depth[:, None], (512, 512), mode='bicubic', align_corners=False)
        out = data.scale(pixels[0, 0].cpu().numpy())
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out).save(path)
        return out

    def load_controls(self, names):
        for name in set(names) - self.controls.keys():
            model = ControlNetModel.from_pretrained('weights/' + name, variant='fp16', torch_dtype=DTYPE)
            self.controls[name] = model.requires_grad_(False).eval().cuda()

    def predict(self, noisy, t, text, x, controls=None):
        extra = {}
        with torch.autocast('cuda', dtype=DTYPE):
            if controls:
                outputs = [(weight, self.controls[name](noisy, t, text, maps, return_dict=False))
                           for name, (weight, maps) in controls.items()]
                down, mid = combine(outputs)
                extra = dict(down_block_additional_residuals=down, mid_block_additional_residual=mid)
            z = torch.cat((noisy, x), dim=1) if self.paired else noisy
            return self.unet(z, t, text, **extra).sample.float()

    def sample(self, x, text, noise, controls, steps=25, strength=.75):
        sampler = DDIMScheduler.from_config(self.ddpm.config)
        sampler.set_timesteps(steps if self.paired else round(steps / strength), device='cuda')
        ts = sampler.timesteps[-steps:]
        z = noise if self.paired else sampler.add_noise(x, noise, ts[:1])
        for t in ts:
            eps = self.predict(sampler.scale_model_input(z, t), t, text, x, controls)
            z = sampler.step(eps, t, z).prev_sample
        return z

    def restore(self, state):
        params = self.parameters()
        if params.keys() != state.keys():
            raise ValueError('Incompatible editor checkpoint')
        with torch.no_grad():
            for name, weight in state.items():
                params[name].copy_(weight)
