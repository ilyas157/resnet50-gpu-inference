#!/bin/bash
#SBATCH -J resnet-pruning
#SBATCH -o resnet-pruning-%j.out
#SBATCH -t 01:00:00
#SBATCH -c 32
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
# Pruning of the FP32 model, no retraining
# unstructured:    30%, 50%, 70% of the weights set to 0
# structured:      10%, 30%, 50% of the filters removed inside each block

for pct in 30 50 70; do
    python -u resnet.py bench fp32 unstructured $pct
done
for pct in 10 30 50; do
    python -u resnet.py bench fp32 structured $pct
done