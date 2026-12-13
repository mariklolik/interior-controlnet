set -eu
umask 077
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
d=reports/xl01/_system/calibration/weights
mkdir -p "$d"
hf download shi-labs/oneformer_demo ade20k_panoptic.json --repo-type dataset --revision 4d683bd5bf84e9c8b5537dce306230bde409fe89 --local-dir weights/segment
hf download shi-labs/oneformer_ade20k_swin_large --revision 4a5bac8e64f82681a12db2e151a4c2f4ce6092b2 --include '*.json' '*.txt' pytorch_model.bin --local-dir weights/segment
hf download Intel/zoedepth-nyu --revision 52ae69caf7896c927909b3ceab4249c235e16dc1 --include '*.json' model.safetensors --local-dir "$d/zoe"
hf download google/siglip-base-patch16-224 --revision 7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed --include '*.json' '*.model' model.safetensors --local-dir "$d/siglip"
uv pip install --target "$d/vendor" --no-deps lpips==0.1.4
sha256sum -c scripts/metrics/xl_weights.sha256
python -c 'from torchvision.models import alexnet,AlexNet_Weights; alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)'
base=$(python -c 'import torch; print(torch.hub.get_dir())')
echo "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02  $base/checkpoints/alexnet-owt-7be5be79.pth" | sha256sum -c -
