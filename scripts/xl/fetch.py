import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download, hf_hub_url

from .model import sha

REVISIONS = {
    'xl': ('diffusers/stable-diffusion-xl-1.0-inpainting-0.1','115134f363124c53c7d878647567d04daf26e41e'),
    'xl_depth': ('diffusers/controlnet-depth-sdxl-1.0','17bb97973f29801224cd66f192c5ffacf82648b4'),
    'xl_canny': ('diffusers/controlnet-canny-sdxl-1.0','eb115a19a10d14909256db740ed109532ab1483c'),
}
SUMS = """
308a792b15086bf89807b88729ef80d33d5b8264b14a96b57d2c92b5ab7f5a53  weights/xl/model_index.json
a8e9a8517e8739938ea85819012bad195d41ccb3e11e2501cf196da64099b1f6  weights/xl/scheduler/scheduler_config.json
46ae51fa8bde7817168d97faa0556cc0ac42ec0a7a53248bab4a52f8f5866f13  weights/xl/text_encoder/config.json
fc83cf401d930147807e7c44021c164bcc5508c9d4cc0ff35f4e354685ca9cd0  weights/xl/text_encoder/model.fp16.safetensors
fbcd3aad07a99e28d4c51550bd798903922083527ec69ad026f25699518af82d  weights/xl/text_encoder_2/config.json
a8622bd41f8d359df484fdf9de091edb9337a2fd747f0a5c9c320a62e24d1fd3  weights/xl/text_encoder_2/model.fp16.safetensors
9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a  weights/xl/tokenizer/merges.txt
c4864a9376a8401918425bed71fc14fc0e81f9b59ec45c1cf96cccb2df508eac  weights/xl/tokenizer/special_tokens_map.json
19d7b034cb0cc3ce9766c2231373ab8aa8991fc72e2c8f76558bfaae3de0d563  weights/xl/tokenizer/tokenizer_config.json
e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349  weights/xl/tokenizer/vocab.json
9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a  weights/xl/tokenizer_2/merges.txt
f118ab3a983206e4f32583448de6bd6aae4ee21869135cef1f5848a753cdaab6  weights/xl/tokenizer_2/special_tokens_map.json
c9d23941f76a41cbd50eda9290f57be7828f0a7a677939e9ef181f7e12bd1bdf  weights/xl/tokenizer_2/tokenizer_config.json
e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349  weights/xl/tokenizer_2/vocab.json
aaedf41fbcb29d2d8725241413b8525bd97005dea3f86d8056199469032537e9  weights/xl/unet/config.json
6470840731e98cc16713ddf3ac7ee458c9fdbcb881a98c6727cd4a938f227d3f  weights/xl/unet/diffusion_pytorch_model.fp16.safetensors
b822341e6125efedebffb8e3f35e7288aab06bb4c49853d50a16964bf104a727  weights/xl/vae/config.json
98a14dc6fe8d71c83576f135a87c61a16561c9c080abba418d2cc976ee034f88  weights/xl/vae/diffusion_pytorch_model.safetensors
81f9bfed178f666c332892cd568a78ed8918fe08aaee994d05428a75ab44f2ca  weights/xl_canny/config.json
b2e7d3921058a442cc80430d1ec8847f42599c705e2451c95e77cf4dcf8d6c25  weights/xl_canny/diffusion_pytorch_model.fp16.safetensors
5cbf68b91bd3065716b88b9ef85785023fef6f59ffae2d5762b05553cef9450d  weights/xl_depth/config.json
66a6813e6bd7270ecfe68206a59ddd605a011ae85321188376605c66e0a4f303  weights/xl_depth/diffusion_pytorch_model.fp16.safetensors
"""


def sources():
    for line in SUMS.strip().splitlines():
        digest, filename = line.split()
        path = Path(filename)
        repo, revision = REVISIONS[path.parts[1]]
        yield path, digest, dict(repo_id=repo, revision=revision, filename='/'.join(path.parts[2:]),
                                 endpoint='https://huggingface.co')


def main(check_only):
    for path, digest, config in sources():
        if not path.is_file() or sha(path) != digest:
            if check_only:
                raise ValueError(f'Missing or corrupted file {path}')
            hf_hub_download(**config, local_dir=Path(*path.parts[:2]), token=False, force_download=path.exists())
            if sha(path) != digest:
                raise ValueError(f'Checksum failed {path}')
        print(digest, path, hf_hub_url(**config), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only',action='store_true')
    main(parser.parse_args().check_only)
