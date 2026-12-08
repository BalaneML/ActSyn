#!/bin/bash
#PBS -q SQUID-S
#PBS -l elapstim_req=04:00:00
#PBS -l cpunum_job=38
#PBS -N dt_s2_aggw
#PBS -r n
#PBS -m e
#
# 共通の Stage 2 を、L_agg の重みを替えて回す（L_agg^ω、2026-12-07）。Pre-trained（Stage 1）と E0 は既存のものを使い、
# Stage 2 と採点だけを回す。種 × 構成をすべて並べて回す。
#
#   L_agg^ω = mean ω (Â − A*)²、ω ∝ 1 / (V + σ₀²)（--agg-weight var --sigma0）、Â = 予測確率の群平均（--agg-rate prob）
#
# 投入:
#   jobs/submit.sh jobs/train_stage2_agg_weight.sh
#   構成・種を変える: NAMES="attn_lstm lstm" SEEDS="42" jobs/submit.sh -v NAMES,SEEDS jobs/train_stage2_agg_weight.sh
#   損失の設定を変える: AGG_ARGS="--agg-weight var --sigma0 0.0005 --agg-rate onehot" を足して -v に AGG_ARGS も入れる
#
# NAMES は共通の Stage 2 の登録名で、adapter が sample_relaxed_probs を持つもの（attn_*・lstm・gru_minimal）。
# 1 本あたり THREADS スレッド（既定 6、5 本で 30 / 38 コア）。手元の記録では attn_lstm の 1 step は約 2.75 秒
# （6 スレッド、既存の Stage 2 の history.csv）なので、1,000 step と採点で 1 本約 1 時間。
# --resume で続きから回すので、時間切れで止まっても同じコマンドで投入し直せば続く。
#
# 出力（${REPO} 配下、{変種} = _lam0.01_wvar0.001_prate_cpu）:
#   outputs/checkpoints/stage2_common_{名前}{Stage 1 の印}{変種}_seed{種}_all/     ckpt・history.csv
#   data/processed/aggregates/stage2_common_{名前}{Stage 1 の印}{変種}_seed{種}_all.csv   採点
#   outputs/generated/stage2_common_{名前}{Stage 1 の印}{変種}_seed{種}_all_rates.npz     評価のプールの行動者率
#   outputs/logs/s2aggw_{名前}_s{種}.log

cd "${PBS_O_WORKDIR}"
source jobs/_common.sh

SEEDS="${SEEDS:-42 43 44 45 46}"
THREADS="${THREADS:-6}"
NAMES="${NAMES:-attn_lstm}"
AGG_ARGS="${AGG_ARGS:---agg-weight var --sigma0 0.001 --agg-rate prob}"
LOGDIR="${REPO}/outputs/logs"
mkdir -p "${LOGDIR}"
echo "seeds=${SEEDS} threads=${THREADS} names=${NAMES} agg_args=${AGG_ARGS} host=$(hostname) commit=$(git rev-parse --short HEAD)"

# 1 つの構成・種の Stage 2 を回して採点する。引数: 登録名、種
run_one() {
    local name="$1" seed="$2"
    local log="${LOGDIR}/s2aggw_${name}_s${seed}.log"
    export OMP_NUM_THREADS="${THREADS}"
    echo "=== ${name} seed ${seed} Stage 2（${AGG_ARGS}） ===" >> "${log}"
    # shellcheck disable=SC2086  # AGG_ARGS は複数の引数に分ける
    run_cpu python src/models/Stage2_Common/stage2_common.py --model "${name}" --seed "${seed}" --resume \
        --threads "${THREADS}" ${AGG_ARGS} >> "${log}" 2>&1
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
