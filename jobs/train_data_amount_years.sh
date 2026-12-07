#!/bin/bash
#PBS -q SQUID-S
#PBS -l elapstim_req=12:00:00
#PBS -l cpunum_job=38
#PBS -N dt_data_years
#PBS -r n
#PBS -m e
#
# データ量の実験（2026-12-07）の arm = years を CPU ノードで回す。種ごとに LSTM の Stage 1（ATUS 2003〜2024 平日、
# 2020 を除く、117,646 人）→ E0（Pre-trained の採点）→ Stage 2（リハーサルも years）を順に回し、種どうしは並べて回す。
#
# 投入:
#   jobs/submit.sh jobs/train_data_amount_years.sh
#   種を変える: SEEDS="42" THREADS=12 jobs/submit.sh -v SEEDS,THREADS jobs/train_data_amount_years.sh
#
# 先に置くもの（git 管理外）:
#   data/processed/atus0324/atus0324_stula_common12_dataset.csv（src/common/preprocess/atus/preprocess_multiyear.py の出力）
#
# 1 本あたり THREADS スレッド（既定 12、3 本で 36 / 38 コア）。出力が既にある段は飛ばす。Stage 2 は --resume で続きから
# 回すので、時間切れで止まっても同じコマンドで投入し直せば続く。Stage 1 は途中保存が無い（早期終了つき、epoch の上限 1,000）。
# 手元の M4（CPU 4 スレッド）で 1 epoch の学習は約 27 秒（2026-12-07、460 バッチ）。
#
# 出力（${REPO} 配下）:
#   outputs/checkpoints/lstm_aggregate_time_learned_h64_wd0.01_datayears{接尾辞}.pt                       Stage 1（val 最良）
#   data/processed/aggregates/stage2_common_lstm_datayears_time_learned_h64_wd0.01_seed{種}_zeroshot.csv    E0
#   data/processed/aggregates/stage2_common_lstm_datayears_time_learned_h64_wd0.01_lam0.01_cpu_seed{種}_all.csv  Stage 2
#   outputs/generated/stage2_common_lstm_datayears_*_rates.npz                                              評価のプールの率
#   outputs/logs/data_amount/years_s{種}.log

cd "${PBS_O_WORKDIR}"
source jobs/_common.sh

SEEDS="${SEEDS:-42 43 44}"
THREADS="${THREADS:-12}"
NAME="lstm_datayears"
TAG="_time_learned_h64_wd0.01"
DATA="${REPO}/data/processed/atus0324/atus0324_stula_common12_dataset.csv"
LOGDIR="${REPO}/outputs/logs/data_amount"
mkdir -p "${LOGDIR}"
echo "seeds=${SEEDS} threads=${THREADS} host=$(hostname) commit=$(git rev-parse --short HEAD)"
if [ ! -f "${DATA}" ]; then
    echo "ERROR: ${DATA} が無い（手元で preprocess_multiyear.py を回して置く）"
    exit 1
fi

# 1 つの種を最後まで回す。引数: 種
run_one() {
    local seed="$1"
    local suffix=""
    [ "${seed}" != "42" ] && suffix="_s${seed}"
    local log="${LOGDIR}/years_s${seed}.log"
    export OMP_NUM_THREADS="${THREADS}"
    local stage1="${REPO}/outputs/checkpoints/lstm_aggregate${TAG}_datayears${suffix}.pt"
    if [ -f "${stage1}" ]; then
        echo "=== Stage 1: ${stage1} があるので飛ばす ===" >> "${log}"
    else
        echo "=== Stage 1 ===" >> "${log}"
        run_cpu python src/models/LSTM_Aggregate/model.py --data-arm years --seed "${seed}" --hidden 64 \
            --weight-decay 0.01 --no-pool >> "${log}" 2>&1 || return 1
    fi
    local e0="${REPO}/data/processed/aggregates/stage2_common_${NAME}${TAG}_seed${seed}_zeroshot.csv"
    if [ -f "${e0}" ]; then
        echo "=== E0: ${e0} があるので飛ばす ===" >> "${log}"
    else
        echo "=== E0 ===" >> "${log}"
        run_cpu python src/models/Stage2_Common/stage2_common.py --model "${NAME}" --seed "${seed}" --zero-shot \
            --threads "${THREADS}" >> "${log}" 2>&1 || return 1
    fi
    echo "=== Stage 2 ===" >> "${log}"
    run_cpu python src/models/Stage2_Common/stage2_common.py --model "${NAME}" --seed "${seed}" --resume \
        --threads "${THREADS}" >> "${log}" 2>&1 || return 1
}

pids=()
for seed in ${SEEDS}; do
    run_one "${seed}" &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
done
echo "exit status: ${status}"
exit "${status}"
