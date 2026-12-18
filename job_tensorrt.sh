#!/bin/bash
#SBATCH -J resnet-tensorrt
#SBATCH -o resnet-tensorrt-%j.out
#SBATCH -t 01:00:00
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
# TensorRT (through ONNX Runtime): FP16, INT8 (needs the calibration first), FP16 on the semi-structured model

python -u resnet.py trt fp16
python -u resnet.py calibrate
python -u resnet.py trt int8
python -u resnet.py trt fp16_semistructured   # semi-structured (2:4) model, sparse Tensor Cores