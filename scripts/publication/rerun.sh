set -eu
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
base=data/front_v2/independent01
paper=reports/xl01/paper
sys=reports/xl01/_system
case "$1" in
front)
    test ! -e "$base"
    bash scripts/front/download.sh "$base"
    ln -s "$base/_system/archives" archives
    for pass in review1 review2 accept;do
        python scripts/front/build.py "$base" --workers 2
        python scripts/front/preview.py "$base"
        python scripts/front/validate.py "$base"
        if [ "$pass" = review1 ];then
            python scripts/front/review.py "$base" review1 8 22 24 26 32 46 49 50 68 73 82 84 85 91 92 94 96 108 111 114 117 122 126 128 133 137 149 162 168 182 183 188 189 190 193 198
        elif [ "$pass" = review2 ];then
            python scripts/front/review.py "$base" review2 171 173 177 191 193
        fi
    done
    python scripts/front/holdout.py audit
    (cd archives && sha256sum -c SHA256SUMS) || { echo $? >data/xl01/_system/archives.exit; exit 1; }
    echo $? >data/xl01/_system/archives.exit
    python scripts/front/holdout.py build --blocked "$paper/blocked.json"
    python -m scripts.xl.inputs
    mkdir -p runs/main/_system
    cp data/xl01/calibration.jsonl runs/main/_system/
    python -m scripts.xl.pairs
    python scripts/front/check_holdout.py
    ;;
weights)
    mkdir -p "$sys/training"
    mkdir -p "$sys/terms"
    cp "$paper"/licenses/{FRONT.pdf,FUTURE.txt,SDXL.md} "$sys/terms/"
    hf download Intel/dpt-hybrid-midas --revision 11eaf7a1cf4bd70740697dbc216f98980c0aeb03 --include '*.json' pytorch_model.bin --local-dir weights/dpt
    bash scripts/metrics/xl_fetch.sh
    python -m scripts.xl.fetch
    cp "$paper/weights.sha256" "$sys/training/hash.sha256"
    sha256sum -c "$sys/training/hash.sha256"
    uv pip install --target "$sys/training/isolator" landlock==1.0.0.dev5
    ;;
prepare)
    export HF_HUB_OFFLINE=1
    python scripts/metrics/xl_cache.py
    python scripts/metrics/xl_calibrate.py
    python scripts/metrics/xl_reference.py
    python -m scripts.xl.plan preview tune compare
    python -m scripts.xl.protocol
    python -m scripts.xl.infer_check
    python -m scripts.xl.jobs preview compare
    python -m scripts.publication.baselines
    ;;
train)
    export HF_HUB_OFFLINE=1
    python -m scripts.xl.train --name pilot --pilot 100 --stop-at 1
    python -m scripts.xl.train --name pilot --pilot 100 --resume 1
    python -m scripts.xl.train --name pilot_mse --pilot 100 --loss mse
    python -m scripts.xl.infer_reload
    python -m scripts.xl.infer_reload --verify
    python -m scripts.xl.train --name main --pause
    ;;
test)
    export HF_HUB_OFFLINE=1
    python scripts/metrics/xl.py "$sys/queue/short_prompt/results.jsonl"
    python -m scripts.xl.infer_isolated
    python -m scripts.xl.freeze lock
    python -m scripts.xl.plan unseen
    python -m scripts.xl.freeze test
    python -m scripts.publication.extra
    python scripts/metrics/xl_watch.py compare test
    python -m scripts.xl.blind prepare
    ;;
*)
    exit 2
    ;;
esac
