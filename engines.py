# Export ResNet-50 to ONNX (needed once, before: python resnet.py trt ...)
#   python engines.py export          (login node: writes resnet50.onnx to $STORE)
#   python engines.py export_semistructured   (login node: same, after semi-structured (2:4) pruning -> resnet50_semistructured.onnx)
import os, sys
import numpy as np
import torch
from torchvision.models import resnet50

from resnet import WEIGHTS, ONNX_FILE, ONNX_SEMI_FILE, prune_semistructured   # same weights and paths


def export(semistructured=False):
    """Write the FP32 model to an ONNX file. TensorRT makes FP16 / INT8 from it."""
    import onnx
    model = resnet50(weights=WEIGHTS).eval()            # eval: BatchNorm uses saved values
    out_file = ONNX_FILE
    if semistructured:
        prune_semistructured(model)                                # 2 of every 4 weights set to 0
        out_file = ONNX_SEMI_FILE
        w = [m.weight for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
        zeros = sum((p == 0).sum().item() for p in w) / sum(p.numel() for p in w)
        print(f"zero weights: {100 * zeros:.1f}% (expect just under 50%: the first conv is skipped)")
    x = torch.randn(1, 3, 224, 224)                     # fake image: only the shape matters
    torch.onnx.export(
        model, x, out_file,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},  # any batch size
        opset_version=17,                               # newest that PyTorch 1.13 can write
    )
    onnx.checker.check_model(out_file)                  # error if the file is broken

    # Check: ONNX Runtime (on CPU) must give the same answer as PyTorch
    import onnxruntime as ort
    sess = ort.InferenceSession(out_file, providers=["CPUExecutionProvider"])
    x = torch.randn(4, 3, 224, 224)                     # batch 4: tests dynamic batch too
    with torch.inference_mode():
        ref = model(x).numpy()
    out = sess.run(None, {"input": x.numpy()})[0]
    diff = np.abs(out - ref).max()
    print(f"saved {out_file} ({os.path.getsize(out_file) / 2**20:.0f} MB)")
    print(f"max difference vs PyTorch: {diff:.2e} (expect below 1e-3)")


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export()
    elif sys.argv[1] == "export_semistructured":
        export(semistructured=True)