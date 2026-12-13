set -eu
run=runs/main
sha256sum -c "$run/_system/protocol.sha256" "$run/_system/final_config.sha256"
read -r ckpt depth canny < <(.venv/bin/python -c 'import yaml; c=yaml.safe_load(open("runs/main/_system/final_config.yaml")); print(c["checkpoint"],c["depth"],c["canny"])')
stage=$1
split=$stage
seeds=(17 42 123)
options=()
modes=(A B C D)
if [ "$stage" = adapted ] || [ "$stage" = oracle ]; then
    split=validation
    seeds=(17)
fi
if [ "$stage" = oracle ]; then
    options=(--oracle)
    modes=(B D)
fi
if [ "$2" = generate ]; then
    .venv/bin/python -m scripts.editor.generate --manifest "$run/_system/$split.jsonl" --stage "$stage" --checkpoint "$ckpt" --seeds "${seeds[@]}" --depth "$depth" --canny "$canny" --modes "${modes[@]}" "${options[@]}"
elif [ "$2" = evaluate ]; then
    .venv/bin/python scripts/metrics/evaluate.py "$stage" --wait 240 --manifest "$split" --seeds "${seeds[@]}" --modes "${modes[@]}"
else
    exit 2
fi
