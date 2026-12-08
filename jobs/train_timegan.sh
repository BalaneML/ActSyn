#!/bin/bash
#PBS -q SQUID-S
#PBS -l elapstim_req=24:00:00
#PBS -l cpunum_job=38
#PBS -N dt_timegan
#PBS -r n
#PBS -m e
#
# P03 TimeGAN を回す。CPU ノードでは Stage 1（3 段）→ E0（比較 C、Pre-trained の採点）→ Stage 2 の比較 D・E を
# 2 本並べて回す。GPU ノードでは Stage 1 だけ回す（CPU との時間の比較用。Stage 2 は CPU の ckpt から始める）。
#
# 投入:
#   CPU ノード: DEVICE=cpu  jobs/submit.sh -v DEVICE jobs/train_timegan.sh
#   GPU ノード: DEVICE=cuda jobs/submit.sh -v DEVICE -l gpunum_job=1 -l elapstim_req=06:00:00 jobs/train_timegan.sh
#   種を変える: SEED=43 を足して -v に SEED も入れる
#
# ★Stage 1 は 10 epoch ごとに latest.pt へ保存し、--resume で続きから回す。Stage 2 も --resume で続く。
#   出力が既にある段は飛ばすので、時間切れで止まっても同じコマンドで投入し直せば続く。
#   elapstim_req=24:00:00 は仮の値。手元の M4（ほかの学習と相乗り・4 スレッド）で段 3 が 1 epoch 28 秒、
#   全体 8.4 時間と測った（2026-12-06）。
#
# 出力（${REPO} 配下）:
#   outputs/checkpoints/timegan_h64{場所}_final{接尾辞}.pt                         Stage 1
#   data/processed/aggregates/stage2_common_timegan_h64_seed{種}_zeroshot.csv      E0（比較 C）
#   outputs/checkpoints/stage2_common_timegan{,_sup}_h64_lam0.01_cpu_seed{種}_all/  Stage 2 の ckpt・history.csv（比較 D・E）
#   outputs/logs/timegan_{stage1,stage2_timegan,stage2_timegan_sup}{場所}_s{種}.log

cd "${PBS_O_WORKDIR}"
source jobs/_common.sh

DEVICE="${DEVICE:-cpu}"
SEED="${SEED:-42}"
THREADS="${THREADS:-16}"
run=run_cpu
place=""
if [ "${DEVICE}" = "cuda" ]; then
    run=run_gpu
    place="_cuda"
    nvidia-smi --query-gpu=name,memory.total --format=csv
fi
SUFFIX=""
[ "${SEED}" != "42" ] && SUFFIX="_s${SEED}"
STAGE1="${REPO}/outputs/checkpoints/timegan_h64${place}_final${SUFFIX}.pt"
E0_CSV="${REPO}/data/processed/aggregates/stage2_common_timegan_h64_seed${SEED}_zeroshot.csv"
LOGDIR="${REPO}/outputs/logs"
mkdir -p "${LOGDIR}"
echo "device=${DEVICE} seed=${SEED} threads=${THREADS} host=$(hostname) commit=$(git rev-parse --short HEAD)"

if [ -f "${STAGE1}" ]; then
    echo "=== Stage 1: ${STAGE1} があるので飛ばす ==="
else
    echo "=== Stage 1 ==="
    OMP_NUM_THREADS="${THREADS}" ${run} python src/models/TimeGAN/model.py --seed "${SEED}" --device "${DEVICE}" \
        --threads "${THREADS}" --resume >> "${LOGDIR}/timegan_stage1${place}_s${SEED}.log" 2>&1 || exit 1
fi
[ "${DEVICE}" = "cuda" ] && { echo "GPU は Stage 1 だけ。done"; exit 0; }

if [ -f "${E0_CSV}" ]; then
    echo "=== E0: ${E0_CSV} があるので飛ばす ==="
else
    echo "=== E0（比較 C、Pre-trained の採点）==="
    OMP_NUM_THREADS="${THREADS}" ${run} python src/models/Stage2_Common/stage2_common.py --model timegan \
        --seed "${SEED}" --zero-shot --threads "${THREADS}" >> "${LOGDIR}/timegan_e0_s${SEED}.log" 2>&1 || exit 1
fi

echo "=== Stage 2: 比較 D（timegan）と E（timegan_sup）を並べて回す ==="
pids=()
for name in timegan timegan_sup; do
    OMP_NUM_THREADS="${THREADS}" ${run} python src/models/Stage2_Common/stage2_common.py --model "${name}" \
        --seed "${SEED}" --threads "${THREADS}" --resume >> "${LOGDIR}/timegan_stage2_${name}_s${SEED}.log" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
done
echo "exit status: ${status}"
exit "${status}"
