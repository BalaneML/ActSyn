#!/bin/bash
#PBS -q SQUID-S
#PBS -l elapstim_req=00:30:00
#PBS -l cpunum_job=38
#PBS -l gpunum_job=1
#PBS -N dt_ddpm_pools
#PBS -r n
#PBS -m e
#
# 共通 Stage 2 の DDPM（幅 32）の評価のプール（個票）を、Pre-trained と Fine-tuned（学習率 1e-4）で作り直して保存する。
# 群別の評価（G3・G4）で使う。元の採点（ジョブ 1637476・1642417）と同じ GPU で作り、保存済みの *_rates.npz と
# 完全に一致するかを make_eval_pools.py が標準出力に書く（「保存済みの率との最大差」）。
#
# elapstim_req=00:30:00 の根拠: 評価のプール 56,000 本は A100 で 5.4 分（jobs/two_stage_ddpm.sh の実測）。
#   2 本で約 11 分、起動を含めて約 15 分 × 安全率 2 ≒ 30 分
#
# 投入: SEED=42 jobs/submit.sh -v SEED jobs/ddpm_eval_pools.sh
#
# 出力（${REPO} 配下）:
#   outputs/generated/group_eval/stage2_common_ddpm_minimal_ch32_wd0.01_seed{種}_zeroshot_pool.npz
#   outputs/generated/group_eval/stage2_common_ddpm_minimal_ch32_wd0.01_lam0.01_lr0.0001_cuda_seed{種}_all_pool.npz

cd "${PBS_O_WORKDIR}"
source jobs/_common.sh

SEED="${SEED:-42}"
LOG="${WORK}/logs/ddpm_eval_pools_s${SEED}_${PBS_JOBID:-manual}.log"
echo "seed=${SEED}  log=${LOG}"
nvidia-smi --query-gpu=name,memory.total --format=csv

set -o pipefail
{
    run_gpu python src/models/Stage2_Common/make_eval_pools.py --model ddpm_minimal --stage both \
        --seed "${SEED}" --device cuda || exit 1
    echo "=== done ==="
} 2>&1 | tee "${LOG}"
