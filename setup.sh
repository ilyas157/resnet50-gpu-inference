#!/bin/bash
# Run once on the LOGIN node (needs internet, no GPU), with mypython active.
python resnet.py download    # ImageNetV2 + ResNet-50 weights -> $STORE
python engines.py export                  # resnet50.onnx -> $STORE
python engines.py export_semistructured   # same, after semi-structured (2:4) pruning