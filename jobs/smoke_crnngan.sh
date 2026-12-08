#!/bin/bash
#PBS -q DBG
#PBS -l elapstim_req=00:10:00
#PBS -l cpunum_job=8
#PBS -N dt_smoke_crnngan
#PBS -r n
#
# P02 C-RNN-GAN の単体テストと、1 epoch の時間の測定を DBG キュー（最大 10 分）で回す。
# 本番（jobs/train_crnngan.sh）の前に、CPU ノードと GPU ノードのそれぞれで 1 回通す。
# 測った 1 epoch の時間から、本番の elapstim_req と、CPU と GPU のどちらが速いかを決める。
#
# 投入:
#   DEVICE=cpu  jobs/submit.sh -v DEVICE jobs/smoke_crnngan.sh                                  # CPU ノード（8 コア）
#   DEVICE=cuda jobs/submit.sh -v DEVICE -l cpunum_job=38 -l gpunum_job=1 jobs/smoke_crnngan.sh   # GPU ノード
#
#   DEVICE=cuda TEST=0 jobs/submit.sh -v DEVICE,TEST -l cpunum_job=38 -l gpunum_job=1 jobs/smoke_crnngan.sh  # 時間だけ
#
# THREADS（既定 8）は torch の CPU のスレッド数。GPU でも生成の Gumbel の乱数は CPU で引く。
# TEST=0 なら単体テストを飛ばす。GPU ノードでは単体テスト f（CPU で回す共通の Stage 2）が遅く、
# 10 分を超えて時間の測定まで届かなかった（2026-12-06、ジョブ 1867566）。
# GPU の投入で -l cpunum_job=8,gpunum_job=1 とまとめて書くと「Exceeded resource limit」で受け付けられなかった（ジョブ 1867565）。
# -l を 2 つに分けて cpunum_job=38 にすると通った。

cd "${PBS_O_WORKDIR}"
source jobs/_common.sh

DEVICE="${DEVICE:-cpu}"
THREADS="${THREADS:-8}"
echo "device=${DEVICE} threads=${THREADS} host=$(hostname) commit=$(git rev-parse --short HEAD)"
[ "${DEVICE}" = "cuda" ] && nvidia-smi --query-gpu=name,memory.total --format=csv

run=run_cpu
[ "${DEVICE}" = "cuda" ] && run=run_gpu
status_test=skipped
if [ "${TEST:-1}" = "1" ]; then
    echo "=== 単体テスト（CPU）==="
    OMP_NUM_THREADS="${THREADS}" ${run} python src/models/CRNNGAN/test_model.py
    status_test=$?
fi

echo "=== 1 epoch の時間（${DEVICE}）==="
${run} python src/models/CRNNGAN/model.py --measure --device "${DEVICE}" --threads "${THREADS}"
status_measure=$?

echo "exit status: test=${status_test} measure=${status_measure}"
