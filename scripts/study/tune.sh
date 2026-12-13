set -eu
run=runs/main
sha256sum -c "$run/_system/protocol.sha256"
epoch=$(.venv/bin/python scripts/study/selection.py epoch)
ckpt="$run/_system/editor/main/epoch-$epoch.pt"
for strength in "$@"; do
    stage=scale$(printf '%02d' "$strength")
    weight=$(awk -v v="$strength" 'BEGIN {print v/10}')
    .venv/bin/python -m scripts.editor.generate --manifest "$run/_system/validation.jsonl" --stage "$stage" --checkpoint "$ckpt" --modes B C --depth "$weight" --canny "$weight"
    .venv/bin/python scripts/metrics/evaluate.py "$stage" --modes B C
done
