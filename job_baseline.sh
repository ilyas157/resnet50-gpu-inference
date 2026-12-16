#!/bin/bash
#SBATCH -J resnet-precisions
#SBATCH -o resnet-precisions-%j.out
#SBATCH -t 00:45:00
#SBATCH -c 32
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
# source ~/venvs/pah/bin/activate

for p in fp32 tf32 fp16 bf16; do
    python resnet.py bench $p
done