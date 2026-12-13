set -eu
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_ENDPOINT=https://huggingface.co HF_HUB_DISABLE_IMPLICIT_TOKEN=1
hf download shi-labs/oneformer_demo ade20k_panoptic.json --repo-type dataset --revision 4d683bd5bf84e9c8b5537dce306230bde409fe89 --local-dir weights/segment
hf download shi-labs/oneformer_ade20k_swin_large --revision 4a5bac8e64f82681a12db2e151a4c2f4ce6092b2 --include '*.json' '*.txt' pytorch_model.bin --local-dir weights/segment
hf download depth-anything/Depth-Anything-V2-Small-hf --revision 5426e4f0f36572d16453bbda7a8389317b1bef99 --include '*.json' model.safetensors --local-dir weights/estimate
hf download trl-archive/ddpo-aesthetic-predictor aesthetic-model.pth --revision cf4bd10345610935a80a5d3be9a3133c50f121e4 --local-dir weights/quality
hf download openai/clip-vit-large-patch14 --revision 32bd64288804d66eefd0ccbe215aa642df71cc41 --include '*.json' '*.txt' model.safetensors --local-dir weights/quality
sha256sum -c scripts/metrics/SHA256SUMS
