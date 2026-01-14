#!/bin/bash
SCRIPT='gpt_tuning.py'

TRAIN_PARAMS=""
#DIST_PARAMS="--graph_type=er --graph_params=0.6 --backend=gloo"
DIST_PARAMS="--graph_type=cycle --backend=gloo"

# Optimizer parameters
OPTIM_LIST=(
    "--optimizer=DSGD"
)

for OPTIM_PARAMS in "${OPTIM_LIST[@]}"; do
    echo ">>> Running with: ${OPTIM_PARAMS}"
    PARAMS="${OPTIM_PARAMS} ${TRAIN_PARAMS} ${DIST_PARAMS}" SCRIPT=${SCRIPT} ./run.sh "$@"
done

read -p "Press Enter to close the terminal..."