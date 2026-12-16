#!/bin/bash
#SBATCH -J resnet-all
#SBATCH -o resnet-all-%j.out
#SBATCH -t 01:00:00
#SBATCH -c 32
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1

# Start a clean CSV: old runs are kept aside in old_tries.csv
mv results/results.csv results/old_tries.csv 2>/dev/null

nvidia-smi --query-gpu=name,driver_version --format=csv

# PyTorch
for p in fp32 tf32 fp16; do
    python resnet.py bench $p
done

# TensorRT
python resnet.py trt fp16