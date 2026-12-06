#!/bin/bash
#PBS -q SQUID-S
#PBS -l elapstim_req=12:00:00
#PBS -l cpunum_job=38
#PBS -N dt_attn_rnn
#PBS -r n
#PBS -m e
#
# P06 Attention RNN を CPU ノードで回す。構成ごとに Stage 1 → E0（Pre-trained の採点）→ Stage 2 → 注意の重みの図を
# 順に回し、構成どうしは並べて回す。比較の相手の LSTM・GRU は共通の Stage 2 の結果（種 42）をそのまま使う。
#
# 投入:
#   jobs/submit.sh jobs/train_attention_rnn.sh
#   構成を絞る: NAMES="attn_lstm attn_gru" jobs/submit.sh -v NAMES jobs/train_attention_rnn.sh
#   種を変える: SEEDS="43 44 45 46" を足して -v に SEEDS も入れる（種 × 構成をすべて並べて回す）
#   基準も回す: NAMES に lstm・gru_minimal を入れると、Stage 1 と図を飛ばして E0 と Stage 2 だけ回す
#     例: SEEDS="43 44 45 46" NAMES="attn_lstm attn_gru lstm gru_minimal" THREADS=2 jobs/submit.sh -v SEEDS,NAMES,THREADS jobs/train_attention_rnn.sh
#
# NAMES は共通の Stage 2 の登録名（attn_{lstm,gru}[_dot|_multihead]、lstm、gru_minimal）。1 本あたり THREADS スレッド
# （既定 6、6 本で 36 / 38 コア）。lstm・gru_minimal の Stage 1 の ckpt は先に outputs/checkpoints/ に置いておく。
# 出力が既にある段は飛ばす。Stage 2 は --resume で続きから回すので、時間切れで止まっても同じコマンドで投入し直せば続く。
# Stage 1 は途中保存が無い（早期終了つき、epoch の上限 1,000）。手元の M4（6 スレッド）で 1 epoch は additive 2.3 秒・
# dot 0.7 秒・multihead 1.0 秒（2026-12-06）なので、上限まで回っても additive で約 40 分。
#
# 出力（${REPO} 配下）:
#   outputs/checkpoints/attn_{cell}_{注意}_h64_wd0.01{接尾辞}.pt                         Stage 1（val 最良）
#   data/processed/aggregates/stage2_common_{名前}_{注意}_h64_wd0.01_seed{種}_zeroshot.csv  E0
#   data/processed/aggregates/stage2_common_{名前}_{注意}_h64_wd0.01_lam0.01_cpu_seed{種}_all.csv  Stage 2 の採点
#   outputs/generated/attn_{cell}_{注意}_h64_wd0.01{接尾辞}_attention.npz、src/models/AttentionRNN/figures/   注意の重み
#   outputs/logs/attn_{名前}_s{種}.log

cd "${PBS_O_WORKDIR}"
source jobs/_common.sh

SEEDS="${SEEDS:-${SEED:-42}}"
THREADS="${THREADS:-6}"
NAMES="${NAMES:-attn_lstm attn_gru attn_lstm_dot attn_gru_dot attn_lstm_multihead attn_gru_multihead}"
LOGDIR="${REPO}/outputs/logs"
mkdir -p "${LOGDIR}"
echo "seeds=${SEEDS} threads=${THREADS} names=${NAMES} host=$(hostname) commit=$(git rev-parse --short HEAD)"

# 1 つの構成・種を最後まで回す。引数: 登録名、種
run_one() {
    local name="$1" seed="$2"
    local suffix=""
    [ "${seed}" != "42" ] && suffix="_s${seed}"
    local log="${LOGDIR}/attn_${name}_s${seed}.log"
    local tag cell="" att=""
    export OMP_NUM_THREADS="${THREADS}"
    case "${name}" in
        lstm|gru_minimal)
            # 基準: Stage 1 は既存の ckpt、図は無い
            tag="_time_learned_h64_wd0.01"
            local prefix="lstm_aggregate"
            [ "${name}" = "gru_minimal" ] && prefix="gru_minimal"
            local stage1="${REPO}/outputs/checkpoints/${prefix}${tag}${suffix}.pt"
            if [ ! -f "${stage1}" ]; then
                echo "=== ${name} Stage 1: ${stage1} が無い ===" >> "${log}"
                return 1
            fi
            ;;
        *)
            local rest="${name#attn_}"
            cell="${rest%%_*}"
            att="additive"
            [ "${rest}" != "${cell}" ] && att="${rest#*_}"
            local att_tag="${att}"
            [ "${att}" = "multihead" ] && att_tag="multihead4"
            tag="_${att_tag}_h64_wd0.01"
            local stage1="${REPO}/outputs/checkpoints/attn_${cell}${tag}${suffix}.pt"
            if [ -f "${stage1}" ]; then
                echo "=== ${name} Stage 1: ${stage1} があるので飛ばす ===" >> "${log}"
            else
                echo "=== ${name} Stage 1 ===" >> "${log}"
                run_cpu python src/models/AttentionRNN/model.py --cell "${cell}" --attention "${att}" --seed "${seed}" \
                    --threads "${THREADS}" >> "${log}" 2>&1 || return 1
            fi
            ;;
    esac
    local e0="${REPO}/data/processed/aggregates/stage2_common_${name}${tag}_seed${seed}_zeroshot.csv"
    if [ -f "${e0}" ]; then
        echo "=== ${name} E0: ${e0} があるので飛ばす ===" >> "${log}"
    else
        echo "=== ${name} E0 ===" >> "${log}"
        run_cpu python src/models/Stage2_Common/stage2_common.py --model "${name}" --seed "${seed}" --zero-shot \
            --threads "${THREADS}" >> "${log}" 2>&1 || return 1
    fi
    echo "=== ${name} Stage 2 ===" >> "${log}"
    run_cpu python src/models/Stage2_Common/stage2_common.py --model "${name}" --seed "${seed}" --resume \
        --threads "${THREADS}" >> "${log}" 2>&1 || return 1
    if [ -n "${cell}" ]; then
        echo "=== ${name} 注意の重み ===" >> "${log}"
        run_cpu python src/models/AttentionRNN/plot_attention.py --cell "${cell}" --attention "${att}" --seed "${seed}" \
            >> "${log}" 2>&1 || return 1
    fi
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
