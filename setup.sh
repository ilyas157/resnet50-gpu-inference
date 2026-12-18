#!/bin/bash
# Run once on the LOGIN node (needs internet, no GPU), with mypython active.
python resnet.py download    # ImageNetV2 + ResNet-50 weights -> $STORE
python engines.py export     # resnet50.onnx -> $STORE