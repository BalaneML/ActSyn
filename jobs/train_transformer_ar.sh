#!/bin/bash
#PBS -q SQUID-S
#PBS -l elapstim_req=08:00:00
#PBS -l cpunum_job=38
#PBS -N dt_tf_ar
#PBS -r n
#PBS -m e
#
# P09 自己回帰 Transformer（src/models/TransformerAR、2026-12-12）を CPU ノードで回す。種ごとに
#   Stage 1 → E0（Pre-trained の採点）→ Stage 2 を 2 通り（並べて回す）
#     素の設定  : λ = 0.01（共通の Stage 2 の既定。LSTM・GRU・Attn-LSTM と同じ）
#     P08 の設定: --agg-weight var --agg-rate prob --gnb-alpha 0.3（P08 と同じ。生成器だけが違う）
# を順に回し、種どうしは並べて回す。最後に種 42 の評価のプールを作る（採点と同じ計算機で作るため）。
#
# 投入:
#   jobs/submit.sh jobs/train_transformer_ar.sh
#   種を変える: SEEDS="42" jobs/submit.sh -v SEEDS jobs/train_transformer_ar.sh
#
# 1 本あたり THREADS スレッド（既定 3。Stage 2 は種 × 2 本 = 10 本で 30 / 38 コア）。
# 出力が既にある段は飛ばす。Stage 2 は --resume で続きから回すので、時間切れで止まっても同じコマンドで投入し直せば続く。
# Stage 1 は途中保存が無い（早期終了つき、epoch の上限 1,000）。手元の M4（6 スレッド）で 1 epoch 約 0.8 秒（2026-12-12）。
#
# 出力（${REPO} 配下、{構成} = _d64_l2_h4_ff128_wd0.01、{接尾辞} は種 42 なら空、それ以外は _s{種}）:
#   outputs/checkpoints/tf_ar{構成}{接尾辞}.pt                                                    Stage 1（val 最良）
#   data/processed/aggregates/stage2_common_tf_ar{構成}_seed{種}_zeroshot.csv                     E0
#   data/processed/aggregates/stage2_common_tf_ar{構成}_lam0.01_cpu_seed{種}_all.csv              Stage 2（素の設定）
#   data/processed/aggregates/stage2_common_tf_ar{構成}_lam0.01_wvar0.001_prate_gnb0.3_cpu_seed{種}_all.csv  Stage 2（P08 の設定）
#   outputs/generated/group_eval/{stem}_pool.npz                                                 種 42 の評価のプール
#   outputs/logs/tf_ar_s{種}.log、tf_ar_s{種}_{plain,p08}.log、cand_pool_{Arm}.log

cd "${PBS_O_WORKDIR}"
source jobs/_common.sh

SEEDS="${SEEDS:-42 43 44 45 46}"
THREADS="${THREADS:-3}"
NAME="tf_ar"
TAG="_d64_l2_h4_ff128_wd0.01"                      # tm.TfConfig().tag()
P08_ARGS="--agg-weight var --agg-rate prob --gnb-alpha 0.3"
LOGDIR="${REPO}/outputs/logs"
mkdir -p "${LOGDIR}"
echo "seeds=${SEEDS} threads=${THREADS} host=$(hostname) commit=$(git rev-parse --short HEAD)"

# Stage 2 を 1 通り回す。引数: 種、ログの印、追加の引数
run_stage2() {
    local seed="$1" label="$2" extra="$3"
    local log="${LOGDIR}/${NAME}_s${seed}_${label}.log"
    echo "=== ${NAME} seed ${seed} Stage 2（${label}: ${extra:-既定}） ===" >> "${log}"
    # shellcheck disable=SC2086  # extra は複数の引数に分ける
    run_cpu python src/models/Stage2_Common/stage2_common.py --model "${NAME}" --seed "${seed}" --resume \
        --threads "${THREADS}" ${extra} >> "${log}" 2>&1
}

# 1 つの種を最後まで回す。引数: 種
run_one() {
    local seed="$1"
    local suffix=""
    [ "${seed}" != "42" ] && suffix="_s${seed}"
    local log="${LOGDIR}/${NAME}_s${seed}.log"
    export OMP_NUM_THREADS="${THREADS}"
    local stage1="${REPO}/outputs/checkpoints/${NAME}${TAG}${suffix}.pt"
    if [ -f "${stage1}" ]; then
        echo "=== Stage 1: ${stage1} があるので飛ばす ===" >> "${log}"
    else
        echo "=== Stage 1 ===" >> "${log}"
        run_cpu python src/models/TransformerAR/model.py --seed "${seed}" --threads "${THREADS}" >> "${log}" 2>&1 \
            || return 1
    fi
    local e0="${REPO}/data/processed/aggregates/stage2_common_${NAME}${TAG}_seed${seed}_zeroshot.csv"
    if [ -f "${e0}" ]; then
        echo "=== E0: ${e0} があるので飛ばす ===" >> "${log}"
    else
        echo "=== E0 ===" >> "${log}"
        run_cpu python src/models/Stage2_Common/stage2_common.py --model "${NAME}" --seed "${seed}" --zero-shot \
            --threads "${THREADS}" >> "${log}" 2>&1 || return 1
    fi
    run_stage2 "${seed}" plain "" &
    local p1=$!
    run_stage2 "${seed}" p08 "${P08_ARGS}" &
    local p2=$!
    local st=0
    wait "${p1}" || st=1
    wait "${p2}" || st=1
    return "${st}"
}

pids=()
for seed in ${SEEDS}; do
    run_one "${seed}" &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
done

# 種 42 の評価のプール（make_eval_pools.py の CANDIDATE_ARMS）。ckpt の SHA-256 が合うプールがあれば飛ばす
if [[ " ${SEEDS} " == *" 42 "* ]]; then
    ppids=()
    for arm in tf_ar tf_ar_omega_gnb0.3; do
        OMP_NUM_THREADS="${THREADS}" run_cpu python src/models/Stage2_Common/make_eval_pools.py --model "${arm}" \
            --stage both --device cpu --threads "${THREADS}" > "${LOGDIR}/cand_pool_${arm}.log" 2>&1 &
        ppids+=($!)
    done
    for pid in "${ppids[@]}"; do
        wait "${pid}" || status=1
    done
fi
echo "exit status: ${status}"
exit "${status}"
