# ResNet-50: PyTorch precisions + TensorRT (through ONNX Runtime).
#   python resnet.py download        (login node: gets data + weights)
#   python resnet.py bench fp32      (GPU node: PyTorch, precisions fp32 tf32 fp16)
#   python resnet.py bench fp32 30   (GPU node: same, with 30% of the weights pruned)
#   python resnet.py trt fp16        (GPU node: TensorRT through ONNX Runtime)
#   python resnet.py calibrate       (GPU node, once: makes the INT8 calibration table)
#   python resnet.py trt int8        (GPU node: TensorRT INT8, needs the table above)
# The ONNX file is made once with: python engines.py export
# Every run adds its rows to results/results.csv
import os, sys, time, tarfile, csv
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.models import resnet50, ResNet50_Weights

# Big files (data + weights) go in $STORE, not in the repo / home
BASE = os.path.join(os.environ.get("STORE", "."), "resnet50-gpu-inference")
os.environ.setdefault("TORCH_HOME", f"{BASE}/models")  # weights saved here
DATA = f"{BASE}/data/imagenetv2-matched-frequency-format-val"
WEIGHTS = ResNet50_Weights.IMAGENET1K_V2
CSV_FILE = "results/results.csv"                       # small, stays in the repo
ONNX_FILE = f"{BASE}/resnet50.onnx"                    # made by: python engines.py export


def load_test_set():
    ds = datasets.ImageFolder(DATA, transform=WEIGHTS.transforms())
    # Folder names "0".."999" are the real labels, but ImageFolder sorts them
    # as text ("0","1","10","100",...). So we fix the labels:
    ds.samples = [(path, int(ds.classes[label])) for path, label in ds.samples]
    # 10 images per class: keep the 1st of each class for INT8 later, test on the 9 others
    return Subset(ds, [i for i in range(len(ds)) if i % 10 != 0])


def load_calib_set():
    ds = load_test_set().dataset        # the full 10,000-image folder, labels fixed
    # the 1st image of each class: exactly the 1000 images the test set skips
    return Subset(ds, [i for i in range(len(ds)) if i % 10 == 0])


def download():
    from huggingface_hub import hf_hub_download
    tar = hf_hub_download("vaishaal/ImageNetV2", "imagenetv2-matched-frequency.tar.gz",
                          repo_type="dataset", local_dir=f"{BASE}/data")
    tarfile.open(tar).extractall(f"{BASE}/data")
    resnet50(weights=WEIGHTS)                           # downloads the weights
    print("test images:", len(load_test_set()), "(expect 9000)")


def save_rows(rows, top1):
    """Add one row per batch size to the CSV (same top-1 on each)."""
    os.makedirs("results", exist_ok=True)
    new_file = not os.path.exists(CSV_FILE)
    with open(CSV_FILE, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["gpu", "engine", "precision", "batch", "p50_ms", "p95_ms", "p99_ms", "img_s", "top1"])
        for r in rows:
            w.writerow(r + [f"{top1:.2f}"])


# ============================================================================
# PyTorch
# ============================================================================
def bench(precision, prune_pct=0):
    # TF32 switches: ON only for "tf32", OFF for the others
    torch.backends.cudnn.allow_tf32 = precision == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
    dtype = {"fp32": torch.float32, "tf32": torch.float32, "fp16": torch.float16}[precision]

    model = resnet50(weights=WEIGHTS).eval()
    engine = "pytorch"
    if prune_pct > 0:
        # Unstructured pruning: in every conv / linear layer, set the prune_pct %
        # smallest weights (by absolute value) to 0. No retraining.
        import torch.nn.utils.prune as prune
        for m in model.modules():
            if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
                prune.l1_unstructured(m, name="weight", amount=prune_pct / 100)
                prune.remove(m, "weight")           # make the zeros permanent
        engine = f"pytorch-prune{prune_pct}"
        # check: how many weights are really 0 now
        w = [m.weight for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
        zeros = sum((p == 0).sum().item() for p in w) / sum(p.numel() for p in w)
        print(f"zero weights: {100 * zeros:.1f}%")
    model = model.cuda().to(dtype)

    gpu = torch.cuda.get_device_name()
    print(f"== {engine} {precision} on {gpu}")
    rows = []

    with torch.inference_mode():
        # 1. latency and throughput, input already on the GPU
        for bs in [1, 8, 32, 128, 256]:
            x = torch.randn(bs, 3, 224, 224, device="cuda", dtype=dtype)
            for _ in range(50):                         # warm-up, not counted
                model(x)
            times = []
            for _ in range(300):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                model(x)
                torch.cuda.synchronize()                # wait for the GPU to finish
                times.append((time.perf_counter() - t0) * 1000)
            p50, p95, p99 = np.percentile(times, [50, 95, 99])
            img_s = bs * 1000 / p50
            print(f"bs={bs:>3}  p50={p50:.2f}ms  p95={p95:.2f}ms  p99={p99:.2f}ms  {img_s:.0f} img/s")
            rows.append([gpu, engine, precision, bs, f"{p50:.3f}", f"{p95:.3f}", f"{p99:.3f}", f"{img_s:.1f}"])

        # 2. accuracy on the 9000 test images (same precision as above)
        correct = 0
        for x, y in DataLoader(load_test_set(), batch_size=256, num_workers=8):
            x = x.cuda().to(dtype)
            correct += (model(x).argmax(1).cpu() == y).sum().item()
        top1 = 100 * correct / 9000
        print(f"top-1 accuracy: {top1:.2f}%")

    save_rows(rows, top1)


# ============================================================================
# TensorRT (through ONNX Runtime)
# ============================================================================
def trt(precision):
    import tensorrt
    import onnxruntime as ort          
    if precision == "fp16":
        trt_options = {"trt_fp16_enable": True}         # FP16 inside TensorRT
    elif precision == "int8":
        trt_options = {"trt_int8_enable": True,         # INT8 inside TensorRT
                       "trt_fp16_enable": True,         # layers not in INT8 use FP16, not FP32
                       "trt_int8_calibration_table_name": "calibration.flatbuffers"}  # from: calibrate
    else:
        sys.exit(f"trt {precision}: not supported yet")
    providers = [("TensorrtExecutionProvider", trt_options), "CUDAExecutionProvider"]

    sess = ort.InferenceSession(ONNX_FILE, providers=providers)
    gpu = torch.cuda.get_device_name()
    print(f"== tensorrt {precision} on {gpu}")
    print("providers:", sess.get_providers()) 
    
    if sess.get_providers()[0] != "TensorrtExecutionProvider":
        sys.exit("TensorRT did not load: stopping")        
    rows = []

    
    for bs in [1, 8, 32, 128, 256]:
        x = np.random.randn(bs, 3, 224, 224).astype(np.float32)
        for _ in range(50):                             # warm-up, not counted
            sess.run(None, {"input": x})
        times = []
        for _ in range(300):
            t0 = time.perf_counter()
            sess.run(None, {"input": x})                # returns when the result is ready
            times.append((time.perf_counter() - t0) * 1000)
        p50, p95, p99 = np.percentile(times, [50, 95, 99])
        img_s = bs * 1000 / p50
        print(f"bs={bs:>3}  p50={p50:.2f}ms  p95={p95:.2f}ms  p99={p99:.2f}ms  {img_s:.0f} img/s")
        rows.append([gpu, "tensorrt", precision, bs, f"{p50:.3f}", f"{p95:.3f}", f"{p99:.3f}", f"{img_s:.1f}"])

    # 2. accuracy on the same 9000 test images
    correct = 0
    for x, y in DataLoader(load_test_set(), batch_size=256, num_workers=8):
        out = sess.run(None, {"input": x.numpy()})[0]
        correct += (out.argmax(1) == y.numpy()).sum()
    top1 = 100 * correct / 9000
    print(f"top-1 accuracy: {top1:.2f}%")

    save_rows(rows, top1)


# ============================================================================
# INT8 calibration (run once, before: trt int8)
# ============================================================================
def calibrate():
    """Run the 1000 calibration images through the model, record the range of
    values in every layer, and save it as calibration.flatbuffers (in this folder)."""
    from onnxruntime.quantization import (CalibrationDataReader, create_calibrator,
                                          write_calibration_table, CalibrationMethod)
    batches = iter(DataLoader(load_calib_set(), batch_size=32))

    class Reader(CalibrationDataReader):
        """Gives the calibration tool n batches, then None (= stop)."""
        def __init__(self, n):
            self.n = n
        def get_next(self):
            if self.n == 0:
                return None
            self.n -= 1
            batch = next(batches, None)
            return None if batch is None else {"input": batch[0].numpy()}

    # copy of the model where every layer's output is visible (saved in $STORE)
    cal = create_calibrator(ONNX_FILE, [], augmented_model_path=f"{BASE}/augmented.onnx",
                            calibrate_method=CalibrationMethod.MinMax)
    cal.set_execution_providers(["CUDAExecutionProvider"])
    # 16 rounds x 2 batches x 32 images = all 1000 images. Small rounds keep the
    # memory low: the tool keeps every layer's output until the end of a round.
    for _ in range(16):
        cal.collect_data(Reader(2))
    write_calibration_table(cal.compute_range())
    print("saved calibration.flatbuffers (+ .cache and .json you can read)")


if __name__ == "__main__":
    if sys.argv[1] == "download":
        download()
    elif sys.argv[1] == "bench":
        bench(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    elif sys.argv[1] == "trt":
        trt(sys.argv[2])
    elif sys.argv[1] == "calibrate":
        calibrate()