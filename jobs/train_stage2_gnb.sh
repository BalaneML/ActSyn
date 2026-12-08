#!/bin/bash
#PBS -q SQUID-S
#PBS -l elapstim_req=04:00:00
#PBS -l cpunum_job=38
#PBS -N dt_s2_gnb
#PBS -r n
#PBS -m e
#
# P08 Gradient Norm Balancing（2026-12-08）の比較。共通の Stage 2 を、λ の決め方だけ替えて回す。
# Pre-trained（Stage 1）は既存のものを使い、Stage 2 と採点だけを回す。種をすべて並べて回す。
#
#   固定 λ:  L = L_agg + λ·L_reh（--lam）
#   GNB:     λ_t = α·‖g_agg‖ / (‖g_pre‖ + ε) を移動平均・上下限で整えて毎 step 使う（--gnb-alpha α）
#
# 投入（条件ごとに 1 本、ARGS を -v で渡す）:
#   ARGS="--lam 0"          jobs/submit.sh -v ARGS jobs/train_stage2_gnb.sh
#   ARGS="--gnb-alpha 0.3"  jobs/submit.sh -v ARGS jobs/train_stage2_gnb.sh
#   構成・種を変える: NAMES="attn_lstm lstm" SEEDS="42" を足して -v に NAMES,SEEDS も入れる
#
# 1 本あたり THREADS スレッド（既定 6、5 本で 30 / 38 コア）。attn_lstm は 1,000 step と採点で 1 本約 1 時間。
# --resume で続きから回すので、時間切れで止まっても同じコマンドで投入し直せば続く。
#
# 出力（${REPO} 配下、{変種} = _lam0_cpu や _lam0.01_gnb0.3_cpu）:
#   outputs/checkpoints/stage2_common_{名前}{Stage 1 の印}{変種}_seed{種}_all/     ckpt・history.csv（lam は使った λ_t）
#   data/processed/aggregates/stage2_common_{名前}{Stage 1 の印}{変種}_seed{種}_all.csv   採点
#   outputs/generated/stage2_common_{名前}{Stage 1 の印}{変種}_seed{種}_all_rates.npz     評価のプールの行動者率
#   outputs/logs/s2gnb_{名前}_{ARGS の印}_s{種}.log

cd "${PBS_O_WORKDIR}"
source jobs/_common.sh

SEEDS="${SEEDS:-42 43 44 45 46}"
THREADS="${THREADS:-6}"
NAMES="${NAMES:-attn_lstm}"
ARGS="${ARGS:---gnb-alpha 0.3}"
ARGS_TAG="$(echo "${ARGS}" | tr -d '-' | tr ' ' '_')"          # ログの名前の印（例: gnbalpha_0.3）
LOGDIR="${REPO}/outputs/logs"
mkdir -p "${LOGDIR}"
echo "seeds=${SEEDS} threads=${THREADS} names=${NAMES} args=${ARGS} host=$(hostname) commit=$(git rev-parse --short HEAD)"

# 1 つの構成・種の Stage 2 を回して採点する。引数: 登録名、種
run_one() {
    local name="$1" seed="$2"
    local log="${LOGDIR}/s2gnb_${name}_${ARGS_TAG}_s${seed}.log"
    export OMP_NUM_THREADS="${THREADS}"
    echo "=== ${name} seed ${seed} Stage 2（${ARGS}） ===" >> "${log}"
    # shellcheck disable=SC2086  # ARGS は複数の引数に分ける
    run_cpu python src/models/Stage2_Common/stage2_common.py --model "${name}" --seed "${seed}" --resume \
        --threads "${THREADS}" ${ARGS} >> "${log}" 2>&1
}

pids=()
for seed in ${SEEDS}; do
    for name in ${NAMES}; do
        run_one "${name}" "${seed}" &
        pids+=($!)
    done
done
status=0
for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
done
echo "exit status: ${status}"
exit "${status}"
