#!/bin/bash
SCRIPT='mnist.py'

TRAIN_PARAMS="--dataset=fashionmnist --model=lenet --deterministic --num_workers=2 --val_batch_size=64"
DIST_PARAMS="--graph_type=er --graph_params=0.6 --backend=gloo"
#DIST_PARAMS="--graph_type=cycle --backend=gloo"

# Optimizer parameters
OPTIM_LIST=(
    "--optimizer=DSGD --epochs=1 --batch_size=256 --lr=0.0005"
    "--optimizer=DSGT --epochs=1 --batch_size=256 --lr=0.001"
    "--optimizer=DNASA --epochs=1 --batch_size=256"
    "--optimizer=DNSGD --epochs=1 --batch_size=256 --lr=0.005 --K=2 --Khat=2"
)

for OPTIM_PARAMS in "${OPTIM_LIST[@]}"; do
    echo ">>> Running with: ${OPTIM_PARAMS}"
    PARAMS="${OPTIM_PARAMS} ${TRAIN_PARAMS} ${DIST_PARAMS}" SCRIPT=${SCRIPT} ./run.sh "$@"
done
