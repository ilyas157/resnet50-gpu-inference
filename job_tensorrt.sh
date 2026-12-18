#!/bin/bash
#SBATCH -J resnet-tensorrt
#SBATCH -o resnet-tensorrt-%j.out
#SBATCH -t 01:00:00
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
# TensorRT (through ONNX Runtime): FP16, INT8 (needs the calibration first)

python -u resnet.py trt fp16
python -u resnet.py calibrate
python -u resnet.py trt int8

# TensorRT directly (no ONNX Runtime): normal model vs semi-structured (2:4) model
python -u resnet.py trtdirect dense
python -u resnet.py trtdirect semistructured