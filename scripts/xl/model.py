import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from diffusers import AutoencoderKL, StableDiffusionXLInpaintPipeline
from peft import LoraConfig
from safetensors.torch import load_file

REPORT = Path('reports/xl01/_system/training')
MODELS = Path('models/xl01')
BASE = Path('weights/xl')
DTYPE = torch.bfloat16


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(source, mode='RGB'):
    if isinstance(source, Image.Image):
        return source.convert(mode)
    with Image.open(source) as image:
        return image.convert(mode)


class Geometry:
    def __init__(self, size):
        self.size = size
        ratio = 1024 / np.sqrt(np.prod(size))
        self.content = tuple(round(v * ratio) for v in size)
        self.canvas = tuple((v + 63) // 64 * 64 for v in self.content)
        self.crop = (0, 0, *self.content)
        self.time_ids = (*size[::-1], 0, 0, *self.canvas[::-1])

    def fit(self, image, method=Image.Resampling.LANCZOS):
        if image.size != self.size:
            raise ValueError(f'Size mismatch {image.size} vs {self.size}')
        image = image.resize(self.content, method)
        if self.canvas == self.content:
            return image
        out = Image.new(image.mode, self.canvas)
        out.paste(image)
        return out

    def mask(self, source):
        m = read(source, 'L')
        if set(np.unique(m)) not in ({0,1},{0,255}):
            raise ValueError('Expected nonconstant binary mask')
        return (np.asarray(self.fit(m, Image.Resampling.NEAREST)) > 0).astype(np.float32)

    def restore(self, image):
        return image.crop(self.crop).resize(self.size, Image.Resampling.LANCZOS)


def channels(noisy, mask, masked):
    return torch.cat((noisy, mask, masked), dim=1)


def tensor(images):
    return torch.as_tensor(np.stack(images), device='cuda').permute(0,3,1,2).float() / 255


class Model:
    def __init__(self):
        vae = AutoencoderKL.from_pretrained(BASE / 'vae', torch_dtype=torch.float32)
        self.pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            str(BASE), vae=vae, variant='fp16', torch_dtype=DTYPE, use_safetensors=True,
            local_files_only=True, add_watermarker=False).to('cuda')
        self.unet = self.pipe.unet
        self.vae = self.pipe.vae
        for net in (self.unet, self.vae, self.pipe.text_encoder, self.pipe.text_encoder_2):
            net.requires_grad_(False).eval()
        assert self.unet.config.in_channels == 9 and self.vae.dtype == torch.float32
        self.params = {}
        self.current = None

    def add_lora(self):
        config = LoraConfig(r=16, lora_alpha=16, lora_dropout=.05,
                            target_modules=['to_q','to_k','to_v','to_out.0'])
        self.unet.add_adapter(config)
        self.params = {k:v for k,v in self.unet.named_parameters() if v.requires_grad}
        assert self.params and all('lora_' in k for k in self.params)
        for v in self.params.values():
            v.data = v.data.float()

    @torch.no_grad()
    def adapter(self, path, scale=1.):
        if path is None or scale == 0:
            if self.params:
                self.unet.disable_adapters()
            return
        if not self.params:
            self.add_lora()
        path = Path(path)
        key = (path, path.stat().st_mtime_ns)
        if self.current != key:
            state = load_file(str(path))
            if self.params.keys() != state.keys():
                raise ValueError('Unexpected LoRA keys')
            for k, v in self.params.items():
                v.copy_(state[k])
            self.current = key
        self.unet.enable_adapters()
        self.unet.set_adapters('default', weights=float(scale))
        self.unet.eval()

    def encode(self, pixels):
        z = self.vae.encode(pixels).latent_dist.mode() * self.vae.config.scaling_factor
        if not z.isfinite().all():
            raise ValueError('Non-finite latent')
        return z

    def decode(self, z):
        x = self.vae.decode(z.float() / self.vae.config.scaling_factor).sample
        if not x.isfinite().all():
            raise ValueError('Non-finite decoded image')
        return self.pipe.image_processor.postprocess(x, output_type='pil')

    def text(self, prompts):
        text, _, pooled, _ = self.pipe.encode_prompt(prompts, do_classifier_free_guidance=False)
        return text, pooled

    def predict(self, noisy, mask, masked, t, text, pooled, ids, controls=()):
        extra = {}
        kwargs = dict(encoder_hidden_states=text, added_cond_kwargs=dict(text_embeds=pooled, time_ids=ids))
        with torch.autocast('cuda', dtype=DTYPE):
            for net, cond, weight in controls:
                down, mid = net(noisy, t, **kwargs, controlnet_cond=cond, conditioning_scale=weight, return_dict=False)
                if extra:
                    down = [a+b for a,b in zip(down, extra['down_block_additional_residuals'], strict=True)]
                    mid = mid + extra['mid_block_additional_residual']
                extra = dict(down_block_additional_residuals=down, mid_block_additional_residual=mid)
            return self.unet(channels(noisy, mask, masked), t, **kwargs, **extra).sample.float()
