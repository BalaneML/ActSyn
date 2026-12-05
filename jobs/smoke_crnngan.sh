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
#   DEVICE=cuda jobs/submit.sh -v DEVICE -l cpunum_job=8,gpunum_job=1 jobs/smoke_crnngan.sh     # GPU ノード
#
# THREADS（既定 8）は torch の CPU のスレッド数。GPU でも生成の Gumbel の乱数は CPU で引く。

cd "${PBS_O_WORKDIR}"
source jobs/_common.sh

DEVICE="${DEVICE:-cpu}"
THREADS="${THREADS:-8}"
echo "device=${DEVICE} threads=${THREADS} host=$(hostname) commit=$(git rev-parse --short HEAD)"
[ "${DEVICE}" = "cuda" ] && nvidia-smi --query-gpu=name,memory.total --format=csv

echo "=== 単体テスト（CPU）==="
run=run_cpu
[ "${DEVICE}" = "cuda" ] && run=run_gpu
OMP_NUM_THREADS="${THREADS}" ${run} python src/models/CRNNGAN/test_model.py
status_test=$?

echo "=== 1 epoch の時間（${DEVICE}）==="
${run} python src/models/CRNNGAN/model.py --measure --device "${DEVICE}" --threads "${THREADS}"
status_measure=$?

echo "exit status: test=${status_test} measure=${status_measure}"
