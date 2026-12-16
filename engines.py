# Export ResNet-50 to ONNX (needed once, before: python resnet.py trt ...)
#   python engines.py export           (login node: writes resnet50.onnx to $STORE)
import os, sys
import numpy as np
import torch
from torchvision.models import resnet50

from resnet import WEIGHTS, ONNX_FILE          # same weights and path as resnet.py


def export():
    """Write the FP32 model to an ONNX file. TensorRT makes FP16 / INT8 from it."""
    import onnx
    model = resnet50(weights=WEIGHTS).eval()            # eval: BatchNorm uses saved values
    x = torch.randn(1, 3, 224, 224)                     # fake image: only the shape matters
    torch.onnx.export(
        model, x, ONNX_FILE,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},  # any batch size
        opset_version=17,                               # newest that PyTorch 1.13 can write
    )
    onnx.checker.check_model(ONNX_FILE)                 # error if the file is broken

    # Check: ONNX Runtime (on CPU) must give the same answer as PyTorch
    import onnxruntime as ort
    sess = ort.InferenceSession(ONNX_FILE, providers=["CPUExecutionProvider"])
    x = torch.randn(4, 3, 224, 224)                     # batch 4: tests dynamic batch too
    with torch.inference_mode():
        ref = model(x).numpy()
    out = sess.run(None, {"input": x.numpy()})[0]
    diff = np.abs(out - ref).max()
    print(f"saved {ONNX_FILE} ({os.path.getsize(ONNX_FILE) / 2**20:.0f} MB)")
    print(f"max difference vs PyTorch: {diff:.2e} (expect below 1e-3)")


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export()