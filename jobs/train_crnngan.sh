#!/bin/bash
#PBS -q SQUID-S
#PBS -l elapstim_req=12:00:00
#PBS -l cpunum_job=38
#PBS -N dt_crnngan
#PBS -r n
#PBS -m e
#
# P02 C-RNN-GAN の Stage 1b（LSTM の Pre-trained から敵対的学習、1,000 epoch）を、1 つのジョブの中で
# 複数の構成を並べて回す。CPU ノードでは 1 構成あたり THREADS コアを使い、GPU ノードでは 1 枚の GPU を共有する。
#
# 投入:
#   CPU ノード（38 コアに 4 構成 × 8 スレッド）:
#     VARIANTS=base+nofreeze+fm+softmax DEVICE=cpu jobs/submit.sh -v VARIANTS,DEVICE jobs/train_crnngan.sh
#   GPU ノード（1 枚）:
#     VARIANTS=base DEVICE=cuda jobs/submit.sh -v VARIANTS,DEVICE -l gpunum_job=1 jobs/train_crnngan.sh
#   種を変える: SEED=43 を足して -v に SEED も入れる
#
# 構成の名前（VARIANTS は + でつなぐ。qsub -v ではカンマが区切りになるため）:
#   base     ns・st・凍結あり（既定）       → crnngan_dh64x2{場所}_final.pt
#   nofreeze 凍結の規則を使わない          → crnngan_dh64x2_nofreeze{場所}_final.pt
#   fm       G の損失を特徴の一致にする    → crnngan_dh64x2_fm{場所}_final.pt
#   softmax  識別器に softmax を渡す       → crnngan_dh64x2_fake_softmax{場所}_final.pt
#   {場所} は CPU なら空、GPU なら _cuda（CPU と GPU で同じ構成を回しても上書きしない）
#
# ★10 epoch ごとに latest.pt へ保存し、--resume で続きから回す。時間切れで止まっても、同じコマンドで投入し直せば続く。
#   elapstim_req=12:00:00 は jobs/smoke_crnngan.sh で 1 epoch の時間を測る前の仮の値（測ったら -l elapstim_req= で上書きする）
#
# 出力:
#   ${REPO}/outputs/checkpoints/crnngan*                 ckpt（model.py の docstring）
#   ${REPO}/outputs/logs/crnngan_{構成}{場所}_s{種}.log    構成ごとのログ

cd "${PBS_O_WORKDIR}"
source jobs/_common.sh

VARIANTS="${VARIANTS:-base}"
DEVICE="${DEVICE:-cpu}"
SEED="${SEED:-42}"
THREADS="${THREADS:-8}"
run=run_cpu
place=""
if [ "${DEVICE}" = "cuda" ]; then
    run=run_gpu
    place="_cuda"
    nvidia-smi --query-gpu=name,memory.total --format=csv
fi
echo "variants=${VARIANTS} device=${DEVICE} seed=${SEED} threads=${THREADS} host=$(hostname) commit=$(git rev-parse --short HEAD)"
mkdir -p "${REPO}/outputs/logs"

variant_args() {
    case "$1" in
        base)     echo "" ;;
        nofreeze) echo "--no-freeze" ;;
        fm)       echo "--g-loss fm" ;;
        softmax)  echo "--fake-input softmax" ;;
        *) echo "ERROR: 未知の構成 $1" >&2; return 1 ;;
    esac
}

pids=()
IFS='+' read -r -a names <<< "${VARIANTS}"
for name in "${names[@]}"; do
    extra="$(variant_args "${name}")" || exit 1
    log="${REPO}/outputs/logs/crnngan_${name}${place}_s${SEED}.log"
    echo "=== ${name}: ${extra:-（既定）} → ${log}"
    # shellcheck disable=SC2086  # extra は空白で分けて渡す
    OMP_NUM_THREADS="${THREADS}" ${run} python src/models/CRNNGAN/model.py --seed "${SEED}" --device "${DEVICE}" \
        --threads "${THREADS}" --resume ${extra} >> "${log}" 2>&1 &
    pids+=($!)
done

status=0
for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
done
echo "exit status: ${status}"
exit "${status}"
