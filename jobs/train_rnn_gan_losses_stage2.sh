#!/bin/bash
#PBS -q SQUID-S
#PBS -l elapstim_req=08:00:00
#PBS -l cpunum_job=38
#PBS -N dt_rnngan_s2
#PBS -r n
#PBS -m e
#
# P04 の損失の比較（BCE-GAN-RNN・WGAN-RNN）の Stage 2 を CPU ノードで並べて回す（2026-12-06 ユーザー決定: 4 本とも回す）。
# 1 本ごとに E0（Pre-trained の採点）→ 共通の Stage 2（λ 0.01・1,000 step・最終 step）。
# 出発点は jobs/train_rnn_gan_losses.sh の Stage 1 の最終 epoch（src/models/RCGAN/stage2_adapter.py の CONFIGS）。
# WGAN-GP-RNN は P01 の rcgan_ch64（手元の M4 で Stage 2 済み）を使うので入れない。
#
# 投入:
#   jobs/submit.sh jobs/train_rnn_gan_losses_stage2.sh
#   一部だけ: NAMES="rcgan_wgan_ch128" jobs/submit.sh -v NAMES jobs/train_rnn_gan_losses_stage2.sh
#
# Stage 1 の ckpt が無い構成は飛ばす（学習中の構成は、終わってから NAMES を絞って投入し直す）。
# E0 の CSV があれば E0 を飛ばし、Stage 2 は --resume で続く。
# 1 本 THREADS スレッド（既定 8、4 本で 32 / 38 コア）。
#
# 出力（${REPO} 配下）:
#   data/processed/aggregates/stage2_common_{name}_zs16_h64_ch{幅}_{loss}_seed{種}_zeroshot.csv   E0
#   outputs/checkpoints/stage2_common_{name}_zs16_h64_ch{幅}_{loss}_lam0.01_cpu_seed{種}_all/     Stage 2
#   outputs/logs/rnngan_s2_{name}_s{種}.log

cd "${PBS_O_WORKDIR}"
source jobs/_common.sh

SEED="${SEED:-42}"
THREADS="${THREADS:-8}"
NAMES="${NAMES:-rcgan_bce_ch128 rcgan_bce_ch64 rcgan_wgan_ch128 rcgan_wgan_ch64}"
SUFFIX=""
[ "${SEED}" != "42" ] && SUFFIX="_s${SEED}"
LOGDIR="${REPO}/outputs/logs"
AGG="${REPO}/data/processed/aggregates"
mkdir -p "${LOGDIR}"
echo "seed=${SEED} threads=${THREADS} names=${NAMES} host=$(hostname) commit=$(git rev-parse --short HEAD)"

# 1 本分: E0 → Stage 2
run_one() {
    local name="$1" log="$2"
    # 保存名の構成の印は _zs16_h64_ch{幅}_{loss}（name の rcgan_{loss}_ch{幅} と順が逆）なので、ファイルの有無は glob で見る
    if compgen -G "${AGG}/stage2_common_${name}_*_seed${SEED}_zeroshot.csv" > /dev/null; then
        echo "=== ${name} E0: CSV があるので飛ばす ===" >> "${log}"
    else
        echo "=== ${name} E0 ===" >> "${log}"
        OMP_NUM_THREADS="${THREADS}" run_cpu python src/models/Stage2_Common/stage2_common.py --model "${name}" \
            --seed "${SEED}" --zero-shot --threads "${THREADS}" >> "${log}" 2>&1 || return 1
    fi
    echo "=== ${name} Stage 2 ===" >> "${log}"
    OMP_NUM_THREADS="${THREADS}" run_cpu python src/models/Stage2_Common/stage2_common.py --model "${name}" \
        --seed "${SEED}" --threads "${THREADS}" --resume >> "${log}" 2>&1
}

pids=()
for name in ${NAMES}; do
    spec="${name#rcgan_}"              # bce_ch128
    loss="${spec%_ch*}"
    width="${spec##*_ch}"
    stage1="${REPO}/outputs/checkpoints/rcgan_zs16_h64_ch${width}_${loss}${SUFFIX}_final.pt"
    if [ ! -f "${stage1}" ]; then
        echo "=== ${name}: ${stage1} が無いので飛ばす ==="
        continue
    fi
    echo "=== ${name} ==="
    run_one "${name}" "${LOGDIR}/rnngan_s2_${name}_s${SEED}.log" &
    pids+=($!)
done
status=0
for pid in ${pids[@]+"${pids[@]}"}; do
    wait "${pid}" || status=1
done
echo "exit status: ${status}"
exit "${status}"
