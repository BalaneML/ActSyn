#!/bin/bash
#PBS -q SQUID-S
#PBS -l elapstim_req=12:00:00
#PBS -l cpunum_job=38
#PBS -N dt_advft
#PBS -r n
#PBS -m e
#
# P07 敵対的損失つきの Fine-tuning（src/models/AdversarialFT）を CPU ノードで回す。2 つの流れを並べて回す:
#   1. gan・lstm の始め方: E0（Pre-trained の採点）→ Stage 2（none は γ なし、adv・fm は GAMMAS の各値）を並べて回す
#      gan の始め方は P02 の敵対的学習の最終 epoch（outputs/checkpoints/crnngan_dh64x2_final.pt）。学習し直さない
#   2. pf の始め方: Professor Forcing の事前学習（1,000 epoch）→ E0 → Stage 2（none と pf × GAMMAS）を並べて回す
#
# 投入:
#   jobs/submit.sh jobs/train_adversarial_ft.sh
#   γ を絞る: GAMMAS="0.01 0.1" jobs/submit.sh -v GAMMAS jobs/train_adversarial_ft.sh
#
# スレッド: Stage 2 は 1 本 THREADS（既定 3）、Professor Forcing は PF_THREADS（既定 8）。
#   最初は Stage 2 の 10 本（30）＋ Professor Forcing（8）= 38 コア。pf の Stage 2 の 5 本は Professor Forcing の後に始まる。
# 時間の目安（手元の M4・3 スレッド、2026-12-06）: Stage 2 の 1 step は none 0.46 秒・adv 0.97 秒（1,000 step で 8〜16 分）。
#   Professor Forcing は 8 スレッドで 1 epoch 7.5 秒（1,000 epoch で約 2.1 時間）。SQUID の CPU は手元より遅い
# 出力が既にある段は飛ばす。Stage 2 と Professor Forcing は --resume で続きから回すので、時間切れで止まっても同じコマンドで
# 投入し直せば続く。
#
# 出力（${REPO} 配下）:
#   outputs/checkpoints/professor_forcing_dh64x2_final.pt                                  Professor Forcing の最終 epoch
#   data/processed/aggregates/stage2_common_{名前}{始め方の印}_seed{種}_zeroshot.csv          E0
#   data/processed/aggregates/stage2_common_{名前}{始め方の印}_lam0.01[_gam{γ}]_cpu_seed{種}_all.csv   Stage 2 の採点
#   outputs/checkpoints/stage2_common_{名前}…_all/history.csv                                1 step ごとの損失・勾配のノルム・cos
#   outputs/logs/advft_{名前}[_gam{γ}]_s{種}.log、outputs/logs/advft_pf_pretrain_s{種}.log
#   {始め方の印} は lstm = _zs16_h64、gan = _dh64x2_zs16_h64、pf = _pfdh64x2_zs16_h64

cd "${PBS_O_WORKDIR}"
source jobs/_common.sh

SEED="${SEED:-42}"
THREADS="${THREADS:-3}"
PF_THREADS="${PF_THREADS:-8}"
GAMMAS="${GAMMAS:-0.001 0.01 0.1 1}"
SUFFIX=""
[ "${SEED}" != "42" ] && SUFFIX="_s${SEED}"
LOGDIR="${REPO}/outputs/logs"
AGG="${REPO}/data/processed/aggregates"
mkdir -p "${LOGDIR}"
echo "seed=${SEED} threads=${THREADS} pf_threads=${PF_THREADS} gammas=${GAMMAS} host=$(hostname) commit=$(git rev-parse --short HEAD)"

# 登録名から始め方の印を返す。引数: 登録名
start_tag() {
    case "$1" in
        advft_lstm_*) echo "_zs16_h64" ;;
        advft_gan_*) echo "_dh64x2_zs16_h64" ;;
        advft_pf_*) echo "_pfdh64x2_zs16_h64" ;;
    esac
}

# E0（Pre-trained の採点）。引数: 登録名
run_e0() {
    local name="$1"
    local csv="${AGG}/stage2_common_${name}$(start_tag "${name}")_seed${SEED}_zeroshot.csv"
    local log="${LOGDIR}/advft_${name}_s${SEED}.log"
    if [ -f "${csv}" ]; then
        echo "=== ${name} E0: ${csv} があるので飛ばす ===" >> "${log}"
        return 0
    fi
    echo "=== ${name} E0 ===" >> "${log}"
    OMP_NUM_THREADS="${THREADS}" run_cpu python src/models/Stage2_Common/stage2_common.py --model "${name}" \
        --seed "${SEED}" --zero-shot --threads "${THREADS}" >> "${log}" 2>&1
}

# Stage 2。引数: 登録名、γ（0 なら --gamma を付けない）
run_stage2() {
    local name="$1" gamma="$2"
    local gtag="" gflag=()
    if [ "${gamma}" != "0" ]; then
        gtag="_gam${gamma}"
        gflag=(--gamma "${gamma}")
    fi
    local csv="${AGG}/stage2_common_${name}$(start_tag "${name}")_lam0.01${gtag}_cpu_seed${SEED}_all.csv"
    local log="${LOGDIR}/advft_${name}${gtag}_s${SEED}.log"
    if [ -f "${csv}" ]; then
        echo "=== ${name}${gtag} Stage 2: ${csv} があるので飛ばす ===" >> "${log}"
        return 0
    fi
    echo "=== ${name}${gtag} Stage 2 ===" >> "${log}"
    OMP_NUM_THREADS="${THREADS}" run_cpu python src/models/Stage2_Common/stage2_common.py --model "${name}" \
        --seed "${SEED}" ${gflag[@]+"${gflag[@]}"} --resume --threads "${THREADS}" >> "${log}" 2>&1
}

# 複数の pid を待ち、1 つでも失敗していれば 1 を返す
wait_all() {
    local status=0 pid
    for pid in "$@"; do
        wait "${pid}" || status=1
    done
    return "${status}"
}

# 流れ 2: Professor Forcing → pf の E0 → pf の Stage 2
pf_branch() {
    local final="${REPO}/outputs/checkpoints/professor_forcing_dh64x2_final${SUFFIX}.pt"
    local log="${LOGDIR}/advft_pf_pretrain_s${SEED}.log"
    if [ -f "${final}" ]; then
        echo "=== Professor Forcing: ${final} があるので飛ばす ===" >> "${log}"
    else
        echo "=== Professor Forcing ===" >> "${log}"
        OMP_NUM_THREADS="${PF_THREADS}" run_cpu python src/models/AdversarialFT/model.py --seed "${SEED}" \
            --threads "${PF_THREADS}" --resume >> "${log}" 2>&1 || return 1
    fi
    run_e0 advft_pf_none || return 1
    local pids=()
    run_stage2 advft_pf_none 0 &
    pids+=($!)
    for g in ${GAMMAS}; do
        run_stage2 advft_pf_pf "${g}" &
        pids+=($!)
    done
    wait_all "${pids[@]}"
}

pf_branch &
pf_pid=$!

# 流れ 1: lstm・gan の始め方
run_e0 advft_lstm_none
run_e0 advft_gan_none
pids=()
run_stage2 advft_lstm_none 0 &
pids+=($!)
run_stage2 advft_gan_none 0 &
pids+=($!)
for g in ${GAMMAS}; do
    run_stage2 advft_gan_adv "${g}" &
    pids+=($!)
    run_stage2 advft_gan_fm "${g}" &
    pids+=($!)
done
status=0
wait_all "${pids[@]}" "${pf_pid}" || status=1
echo "exit status: ${status}"
exit "${status}"
