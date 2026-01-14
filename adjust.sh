#!/bin/bash
SCRIPT='mnist.py'

TRAIN_PARAMS="--deterministic --num_workers=2 --val_batch_size=100"
DIST_PARAMS="--graph_type=er --graph_params=0.6 --backend=gloo"

# 四个优化器的参数
OPTIM_LIST=(
    "--optimizer=DNSGD --epochs=10 --batch_size=100 --lr=0.005 --K=3 --Khat=3 --compression_type=none"
    "--optimizer=DNSGD --epochs=15 --batch_size=150 --lr=0.005 --K=3 --Khat=3 --compression_type=none"
    "--optimizer=DNSGD --epochs=20 --batch_size=200 --lr=0.005 --K=3 --Khat=3 --compression_type=none"
    "--optimizer=DNSGD --epochs=30 --batch_size=300 --lr=0.005 --K=3 --Khat=3 --compression_type=none"
)

for OPTIM_PARAMS in "${OPTIM_LIST[@]}"; do
    echo ">>> Running with: ${OPTIM_PARAMS}"
    PARAMS="${OPTIM_PARAMS} ${TRAIN_PARAMS} ${DIST_PARAMS}" SCRIPT=${SCRIPT} ./run.sh "$@"
done
