#!/bin/bash
#PBS -q SQUID-S
#PBS -l elapstim_req=24:00:00
#PBS -l cpunum_job=38
#PBS -N dt_rnngan_loss
#PBS -r n
#PBS -m e
#
# P04 の損失の比較（BCE-GAN-RNN・WGAN-RNN・WGAN-GP-RNN）の Stage 1 を CPU ノードで並べて回す。
# モデルは P01 RCGAN（src/models/RCGAN/model.py）と同じで、--loss だけを変える。
# WGAN-GP-RNN（既定の loss）は M4 で回した P01 の ckpt（critic の幅 128・64）を使うので、既定では入れない。
#
# 投入:
#   jobs/submit.sh jobs/train_rnn_gan_losses.sh
#   構成を変える: RUNS="bce:128 bce:64 wgan:128 wgan:64 wgan_gp:64" jobs/submit.sh -v RUNS jobs/train_rnn_gan_losses.sh
#   種を変える:   SEED=43 を足して -v に SEED も入れる
#
# RUNS は「loss:critic の幅」を空白で区切る。1 本あたり THREADS スレッド（既定 8、4 本で 32 / 38 コア）。
# 10 epoch ごとに latest.pt へ保存し、--resume で続きから回す。最終 ckpt があれば飛ばすので、
# 時間切れで止まっても同じコマンドで投入し直せば続く。
# elapstim_req=24:00:00 は仮の値。手元の M4 で bce が 1 epoch 約 13 秒（8 スレッド・1 本だけ、2026-12-06）。
# wgan は critic を 5 回更新するので、その数倍かかる見込み。
#
# 出力（${REPO} 配下）:
#   outputs/checkpoints/rcgan_zs16_h64_ch{幅}_{loss}{接尾辞}_{final,valbest}.pt
#   outputs/checkpoints/rcgan_zs16_h64_ch{幅}_{loss}{接尾辞}_run/latest.pt
#   outputs/logs/rnngan_{loss}_ch{幅}_s{種}.log

cd "${PBS_O_WORKDIR}"
source jobs/_common.sh

SEED="${SEED:-42}"
THREADS="${THREADS:-8}"
RUNS="${RUNS:-bce:128 bce:64 wgan:128 wgan:64}"
SUFFIX=""
[ "${SEED}" != "42" ] && SUFFIX="_s${SEED}"
LOGDIR="${REPO}/outputs/logs"
mkdir -p "${LOGDIR}"
echo "seed=${SEED} threads=${THREADS} runs=${RUNS} host=$(hostname) commit=$(git rev-parse --short HEAD)"

pids=()
for run_spec in ${RUNS}; do
    loss="${run_spec%%:*}"
    width="${run_spec##*:}"
    loss_tag="_${loss}"
    [ "${loss}" = "wgan_gp" ] && loss_tag=""
    final="${REPO}/outputs/checkpoints/rcgan_zs16_h64_ch${width}${loss_tag}${SUFFIX}_final.pt"
    if [ -f "${final}" ]; then
        echo "=== ${loss} ch${width}: ${final} があるので飛ばす ==="
        continue
    fi
    echo "=== ${loss} ch${width} ==="
    OMP_NUM_THREADS="${THREADS}" run_cpu python src/models/RCGAN/model.py --seed "${SEED}" --threads "${THREADS}" \
        --loss "${loss}" --critic-hidden "${width}" --resume \
        >> "${LOGDIR}/rnngan_${loss}_ch${width}_s${SEED}.log" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
done
echo "exit status: ${status}"
exit "${status}"
