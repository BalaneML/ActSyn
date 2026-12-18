#!/bin/bash
#PBS -q SQUID-S
#PBS -l elapstim_req=03:00:00
#PBS -l cpunum_job=38
#PBS -N dt_vae_seeds
#PBS -r n
#PBS -m e
#
# VAE_Minimal の種を 43〜46 に広げる（2026-12-18、GNB のモデル別アブレーションの準備）。
# 計画: src/models/Stage2_Common/docs/Stage2_gnb_model_ablation.md
#
# 種ごとに次を順に回す（種は並べて回す）:
#   1. Stage 1（1,000 epoch、val 最良）                        出力が既にあれば飛ばす
#   2. Pre-trained の採点（--zero-shot）                       出力が既にあれば飛ばす
#   3. 今の比較列と同じ共通の Stage 2（λ 0.01・ω 1・式 7）     --resume で続きから
#   4. Pre-trained・Fine-tuned の評価のプール
#
# 投入:
#   jobs/submit.sh jobs/train_vae_seeds.sh
#   種を絞る: SEEDS="43" jobs/submit.sh -v SEEDS jobs/train_vae_seeds.sh
#
# 出力（${REPO} 配下、{接尾辞} は種 42 なら空、それ以外は _s{種}）:
#   outputs/checkpoints/vae_minimal_z16_h222_wd0.01{接尾辞}.pt                                     Stage 1
#   data/processed/aggregates/stage2_common_vae_minimal_z16_h222_wd0.01_seed{種}_zeroshot.csv     Pre-trained の採点
#   data/processed/aggregates/stage2_common_vae_minimal_z16_h222_wd0.01_lam0.01_cpu_seed{種}_all.csv  Fine-tuned の採点
#   outputs/logs/vae_{stage1,e0,stage2,pool_pre,pool_fine}_s{種}.log

cd "${PBS_O_WORKDIR}"
source jobs/_common.sh

SEEDS="${SEEDS:-43 44 45 46}"
THREADS="${THREADS:-6}"
NAME="vae_minimal"
LOGDIR="${REPO}/outputs/logs"
AGG="${REPO}/data/processed/aggregates"
mkdir -p "${LOGDIR}"
echo "seeds=${SEEDS} threads=${THREADS} host=$(hostname) commit=$(git rev-parse --short HEAD)"

# 種の接尾辞（種 42 は空、それ以外は _s{種}。lm.run_suffix と同じ）
suffix() {
    if [ "$1" = "42" ]; then echo ""; else echo "_s$1"; fi
}

# 1 つの種の 1〜4。引数: 種
run_seed() {
    local seed="$1"
    local ckpt="${REPO}/outputs/checkpoints/vae_minimal_z16_h222_wd0.01$(suffix "${seed}").pt"
    local e0="${AGG}/stage2_common_${NAME}_z16_h222_wd0.01_seed${seed}_zeroshot.csv"
    export OMP_NUM_THREADS="${THREADS}"
    if [ -f "${ckpt}" ]; then
        echo "Stage 1: ${ckpt} があるので飛ばす" >> "${LOGDIR}/vae_stage1_s${seed}.log"
    else
        run_cpu python src/models/VAE_Minimal/model.py --seed "${seed}" --threads "${THREADS}" --device cpu \
            >> "${LOGDIR}/vae_stage1_s${seed}.log" 2>&1 || return 1
    fi
    if [ ! -f "${e0}" ]; then
        run_cpu python src/models/Stage2_Common/stage2_common.py --model "${NAME}" --seed "${seed}" --zero-shot \
            --threads "${THREADS}" >> "${LOGDIR}/vae_e0_s${seed}.log" 2>&1 || return 1
    fi
    run_cpu python src/models/Stage2_Common/stage2_common.py --model "${NAME}" --seed "${seed}" --resume \
        --threads "${THREADS}" >> "${LOGDIR}/vae_stage2_s${seed}.log" 2>&1 || return 1
    run_cpu python src/models/Stage2_Common/make_eval_pools.py --model "${NAME}" --stage pre --seed "${seed}" \
        --device cpu --threads "${THREADS}" >> "${LOGDIR}/vae_pool_pre_s${seed}.log" 2>&1 || return 1
    run_cpu python src/models/Stage2_Common/make_eval_pools.py --model "${NAME}" --stage fine --seed "${seed}" \
        --device cpu --threads "${THREADS}" >> "${LOGDIR}/vae_pool_fine_s${seed}.log" 2>&1
}

pids=()
for seed in ${SEEDS}; do
    run_seed "${seed}" &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
done
echo "exit status: ${status}"
exit "${status}"
