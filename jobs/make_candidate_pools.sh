#!/bin/bash
#PBS -q SQUID-S
#PBS -l elapstim_req=04:00:00
#PBS -l cpunum_job=38
#PBS -N dt_cand_pools
#PBS -r n
#PBS -m e
#
# 候補モデル P01〜P08 の評価のプール（個票）を作る（make_eval_pools.py の CANDIDATE_ARMS、種 42）。
# notebooks/eval_candidates/eval_candidates.ipynb が読む。Arm ごとに 1 本ずつ並べて回す（1 本 THREADS スレッド）。
#
# ★プールは採点したのと同じ計算機で作る（採点 CSV とプールが一致するかを eval_overview.verify_scores で確かめるため）。
#   P01 の rcgan_ch64 は Stage 2 を手元で回したので、ここには入れず手元で作る:
#     .venv/bin/python src/models/Stage2_Common/make_eval_pools.py --model rcgan_ch64 --stage both --device cpu
#
# 投入:
#   jobs/submit.sh jobs/make_candidate_pools.sh
#
# 出力: outputs/generated/group_eval/{stem}_pool.npz（ckpt の SHA-256 が合うプールがあれば飛ばす）
#       outputs/logs/cand_pool_{Arm}.log

cd "${PBS_O_WORKDIR}"
source jobs/_common.sh

THREADS="${THREADS:-1}"
ARMS="${ARMS:-rcgan_bce_ch128 rcgan_bce_ch64 rcgan_wgan_ch128 rcgan_wgan_ch64 advft_gan_none timegan timegan_sup attn_lstm attn_gru attn_lstm_dot attn_gru_dot attn_lstm_multihead attn_gru_multihead advft_lstm_none advft_gan_adv_gam0.001 advft_gan_adv_gam0.01 advft_gan_adv_gam0.1 advft_gan_adv_gam1 advft_gan_fm_gam0.001 advft_gan_fm_gam0.01 advft_gan_fm_gam0.1 advft_gan_fm_gam1 advft_pf_none advft_pf_pf_gam0.001 advft_pf_pf_gam0.01 advft_pf_pf_gam0.1 advft_pf_pf_gam1 attn_lstm_omega_gnb0.3}"
LOGDIR="${REPO}/outputs/logs"
mkdir -p "${LOGDIR}"
echo "threads=${THREADS} arms=${ARMS} host=$(hostname) commit=$(git rev-parse --short HEAD)"

pids=()
for arm in ${ARMS}; do
    OMP_NUM_THREADS="${THREADS}" run_cpu python src/models/Stage2_Common/make_eval_pools.py --model "${arm}" \
        --stage both --device cpu --threads "${THREADS}" > "${LOGDIR}/cand_pool_${arm}.log" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
done
echo "exit status: ${status}"
exit "${status}"
