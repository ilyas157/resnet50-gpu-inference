# ResNet-50 with other engines (ONNX Runtime, TensorRT).
#   python engines.py export           (writes resnet50.onnx to $STORE)
# Later: ONNX Runtime and TensorRT runs go here too.
import os, sys
import numpy as np
import torch
from torchvision.models import resnet50

from resnet import BASE, WEIGHTS               # same paths and weights as resnet.py

ONNX_FILE = f"{BASE}/resnet50.onnx"            # ~100 MB, so in $STORE too


def export():
    """Write the FP32 model to an ONNX file. The engines make FP16 / INT8 from it."""
    import onnx
    model = resnet50(weights=WEIGHTS).eval()            
    x = torch.randn(1, 3, 224, 224)                     
    torch.onnx.export(
        model, x, ONNX_FILE,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},  
        opset_version=17,                               
    )
    onnx.checker.check_model(ONNX_FILE)                 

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


def ort_test():
    import onnxruntime as ort
    sess = ort.InferenceSession(ONNX_FILE, providers=["CUDAExecutionProvider"])
    print("providers:", sess.get_providers())

    x = np.random.randn(8, 3, 224, 224).astype(np.float32)
    out = sess.run(None, {"input": x})[0]
    print("output shape:", out.shape)

if __name__ == "__main__":
    if sys.argv[1] == "export":
        export()
    elif sys.argv[1] == "ort_test":
        ort_test()