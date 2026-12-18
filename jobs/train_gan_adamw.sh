#!/bin/bash
#PBS -q SQUID-S
#PBS -l elapstim_req=04:00:00
#PBS -l cpunum_job=38
#PBS -N dt_gan_adamw
#PBS -r n
#PBS -m e
#
# GAN_Minimal（WGAN-GP）の Stage 1 を AdamW で回し直す（2026-12-18 ユーザー決定）。
# 設定書: src/models/GAN_Minimal/docs/GAN_adamw_setup.md
#
# 2 つの段に分けて投入する。段 1 の後で崩れの基準（設定書 §4）を判定してから段 2 を投げる。
#   PHASE=stage1: Stage 1（1,000 epoch）→ Pre-trained の採点（--zero-shot）→ Pre-trained の評価のプール
#   PHASE=stage2: 共通の Stage 2（λ 0.01・ω 1・1,000 step）→ Fine-tuned の評価のプール
#
# 投入（種 42〜46 を並べて回す。1 本 THREADS スレッド、既定 6 で 5 本 30 / 38 コア）:
#   PHASE=stage1 OPTIM=adamw jobs/submit.sh -v PHASE,OPTIM jobs/train_gan_adamw.sh
#   PHASE=stage2 OPTIM=adamw jobs/submit.sh -v PHASE,OPTIM jobs/train_gan_adamw.sh
#   崩れたときの代わり: OPTIM=adamw_wgangp（学習率と β だけ WGAN-GP の値）
#   種を絞る: SEEDS="42" を足して -v に SEEDS も入れる
#
# 出力が既にある工程は飛ばす（Stage 1 の ckpt・採点 CSV）。Stage 2 は --resume で続きから回る。
#
# 出力（${REPO} 配下、{接尾辞} は種 42 なら空、それ以外は _s{種}）:
#   outputs/checkpoints/gan_minimal_z16_h222_{OPTIM}_{final,valbest}{接尾辞}.pt                   Stage 1
#   data/processed/aggregates/stage2_common_gan_minimal_{OPTIM}_final_z16_h222_seed{種}_zeroshot.csv  Pre-trained の採点
#   outputs/checkpoints/stage2_common_gan_minimal_{OPTIM}_final_z16_h222_lam0.01_cpu_seed{種}_all/     Stage 2
#   data/processed/aggregates/stage2_common_gan_minimal_{OPTIM}_final_z16_h222_lam0.01_cpu_seed{種}_all.csv  Fine-tuned の採点
#   outputs/generated/group_eval/stage2_common_gan_minimal_{OPTIM}_final_*_pool.npz                評価のプール
#   outputs/logs/gan_{OPTIM}_{stage1,e0,stage2,pool_pre,pool_fine}_s{種}.log

cd "${PBS_O_WORKDIR}"
source jobs/_common.sh

PHASE="${PHASE:?PHASE=stage1 か stage2 を -v で渡す}"
OPTIM="${OPTIM:-adamw}"
SEEDS="${SEEDS:-42 43 44 45 46}"
THREADS="${THREADS:-6}"
NAME="gan_minimal_${OPTIM}_final"
LOGDIR="${REPO}/outputs/logs"
AGG="${REPO}/data/processed/aggregates"
mkdir -p "${LOGDIR}"
echo "phase=${PHASE} optim=${OPTIM} seeds=${SEEDS} threads=${THREADS} host=$(hostname) commit=$(git rev-parse --short HEAD)"

# 種の接尾辞（種 42 は空、それ以外は _s{種}。lm.run_suffix と同じ）
suffix() {
    if [ "$1" = "42" ]; then echo ""; else echo "_s$1"; fi
}

# 段 1: Stage 1 → Pre-trained の採点 → Pre-trained の評価のプール。引数: 種
phase_stage1() {
    local seed="$1"
    local ckpt="${REPO}/outputs/checkpoints/gan_minimal_z16_h222_${OPTIM}_final$(suffix "${seed}").pt"
    local e0="${AGG}/stage2_common_${NAME}_z16_h222_seed${seed}_zeroshot.csv"
    export OMP_NUM_THREADS="${THREADS}"
    if [ -f "${ckpt}" ]; then
        echo "Stage 1: ${ckpt} があるので飛ばす" >> "${LOGDIR}/gan_${OPTIM}_stage1_s${seed}.log"
    else
        run_cpu python src/models/GAN_Minimal/model.py --seed "${seed}" --optim "${OPTIM}" --threads "${THREADS}" \
            >> "${LOGDIR}/gan_${OPTIM}_stage1_s${seed}.log" 2>&1 || return 1
    fi
    if [ ! -f "${e0}" ]; then
        run_cpu python src/models/Stage2_Common/stage2_common.py --model "${NAME}" --seed "${seed}" --zero-shot \
            --threads "${THREADS}" >> "${LOGDIR}/gan_${OPTIM}_e0_s${seed}.log" 2>&1 || return 1
    fi
    run_cpu python src/models/Stage2_Common/make_eval_pools.py --model "${NAME}" --stage pre --seed "${seed}" \
        --device cpu --threads "${THREADS}" >> "${LOGDIR}/gan_${OPTIM}_pool_pre_s${seed}.log" 2>&1
}

# 段 2: 共通の Stage 2 → Fine-tuned の評価のプール。引数: 種
phase_stage2() {
    local seed="$1"
    export OMP_NUM_THREADS="${THREADS}"
    run_cpu python src/models/Stage2_Common/stage2_common.py --model "${NAME}" --seed "${seed}" --resume \
        --threads "${THREADS}" >> "${LOGDIR}/gan_${OPTIM}_stage2_s${seed}.log" 2>&1 || return 1
    run_cpu python src/models/Stage2_Common/make_eval_pools.py --model "${NAME}" --stage fine --seed "${seed}" \
        --device cpu --threads "${THREADS}" >> "${LOGDIR}/gan_${OPTIM}_pool_fine_s${seed}.log" 2>&1
}

case "${PHASE}" in
    stage1) fn=phase_stage1 ;;
    stage2) fn=phase_stage2 ;;
    *) echo "ERROR: PHASE は stage1 か stage2: ${PHASE}" >&2; exit 1 ;;
esac

pids=()
for seed in ${SEEDS}; do
    "${fn}" "${seed}" &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
done
echo "exit status: ${status}"
exit "${status}"
