#!/bin/bash
#SBATCH -J resnet-baseline
#SBATCH -o resnet-baseline-%j.out
#SBATCH -t 00:30:00
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
# Use the same GPU lines and env setup as in your BERT lab.
# source ~/venvs/pah/bin/activate

python resnet.py bench fp32
python resnet.py bench tf32
