# ResNet-50: PyTorch precisions + TensorRT (through ONNX Runtime).
#   python resnet.py download        (login node: gets data + weights)
#   python resnet.py bench fp32      (GPU node: PyTorch, precisions fp32 tf32 fp16)
#   python resnet.py bench fp32 unstructured 30   (30% of the weights set to 0)
#   python resnet.py bench fp32 structured 30     (30% of the filters removed)
#   python resnet.py trt fp16        (GPU node: TensorRT through ONNX Runtime)
#   python resnet.py calibrate       (GPU node, once: makes the INT8 calibration table)
#   python resnet.py trt int8        (GPU node: TensorRT INT8, needs the table above)
#   python resnet.py trtdirect dense          (GPU node: TensorRT directly, FP16, normal model)
#   python resnet.py trtdirect semistructured (GPU node: same, semi-structured model + sparse Tensor Cores)
# The ONNX files are made once with: python engines.py export / export_semistructured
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
ONNX_SEMI_FILE = f"{BASE}/resnet50_semistructured.onnx"  # made by: python engines.py export_semistructured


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
def prune_semistructured(model):
    """Semi-structured pruning (the "2:4" pattern): for every filter and every kernel position,
    look at the input channels in groups of 4, keep the 2 biggest weights and set
    the other 2 to 0. That is the pattern the A100 sparse Tensor Cores can skip.
    No retraining."""
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d) and m.in_channels % 4 == 0:
            w = m.weight.data                                   # (out, in, kh, kw)
        elif isinstance(m, torch.nn.Linear) and m.in_features % 4 == 0:
            w = m.weight.data[:, :, None, None]                 # treat as (out, in, 1, 1)
        else:
            continue                        # e.g. the first conv: only 3 input channels
        o, i, h, k = w.shape
        g = w.permute(0, 2, 3, 1).reshape(-1, 4)                # rows of 4 input channels
        keep = g.abs().topk(2, dim=1).indices                   # the 2 biggest in each row
        mask = torch.zeros_like(g).scatter_(1, keep, 1.0)       # 1 = keep, 0 = remove
        new = (g * mask).reshape(o, h, k, i).permute(0, 3, 1, 2)
        m.weight.data = new.reshape(m.weight.shape).contiguous()


def shrink(conv, bn, next_conv, keep):
    """Structured pruning of one conv: keep only its `keep` share of filters (the ones
    with the biggest absolute weights), and cut the matching BatchNorm channels and
    the matching input channels of the next conv. Returns the 3 new, smaller layers."""
    k = max(1, int(conv.out_channels * keep))
    score = conv.weight.abs().sum(dim=(1, 2, 3))            # one score per filter
    idx = score.argsort(descending=True)[:k].sort().values  # filters to keep
    new_conv = torch.nn.Conv2d(conv.in_channels, k, conv.kernel_size, conv.stride,
                               conv.padding, bias=False)
    new_conv.weight.data = conv.weight.data[idx].clone()
    new_bn = torch.nn.BatchNorm2d(k)
    for name in ["weight", "bias", "running_mean", "running_var"]:
        getattr(new_bn, name).data = getattr(bn, name).data[idx].clone()
    new_next = torch.nn.Conv2d(k, next_conv.out_channels, next_conv.kernel_size,
                               next_conv.stride, next_conv.padding, bias=False)
    new_next.weight.data = next_conv.weight.data[:, idx].clone()
    return new_conv, new_bn, new_next


def bench(precision, prune_kind=None, pct=0):
    # TF32 switches: ON only for "tf32", OFF for the others
    torch.backends.cudnn.allow_tf32 = precision == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
    dtype = {"fp32": torch.float32, "tf32": torch.float32, "fp16": torch.float16}[precision]

    model = resnet50(weights=WEIGHTS).eval()
    engine = "pytorch"
    if prune_kind == "structured":
        # Structured pruning: inside every block, remove pct % of the filters of
        # conv1 and conv2 (the block's input/output sizes stay the same,
        # because of the shortcut connection). No retraining.
        before = sum(p.numel() for p in model.parameters())
        for layer in [model.layer1, model.layer2, model.layer3, model.layer4]:
            for b in layer:
                b.conv1, b.bn1, b.conv2 = shrink(b.conv1, b.bn1, b.conv2, 1 - pct / 100)
                b.conv2, b.bn2, b.conv3 = shrink(b.conv2, b.bn2, b.conv3, 1 - pct / 100)
        model.eval()                                # the new BatchNorm layers too
        after = sum(p.numel() for p in model.parameters())
        print(f"parameters: {before / 1e6:.1f} M -> {after / 1e6:.1f} M")
        engine = f"pytorch-sprune{pct}"
    elif prune_kind == "unstructured":
        # Unstructured pruning: in every conv / linear layer, set the pct %
        # smallest weights (by absolute value) to 0. No retraining.
        import torch.nn.utils.prune as prune
        for m in model.modules():
            if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
                prune.l1_unstructured(m, name="weight", amount=pct / 100)
                prune.remove(m, "weight")           # make the zeros permanent
        engine = f"pytorch-prune{pct}"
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
    onnx_file, engine = ONNX_FILE, "tensorrt"
    if precision == "fp16":
        trt_options = {"trt_fp16_enable": True}         # FP16 inside TensorRT
    elif precision == "int8":
        trt_options = {"trt_int8_enable": True,         # INT8 inside TensorRT
                       "trt_fp16_enable": True,         # layers not in INT8 use FP16, not FP32
                       "trt_int8_calibration_table_name": "calibration.flatbuffers"}  # from: calibrate
    else:
        sys.exit(f"trt {precision}: not supported yet")
    providers = [("TensorrtExecutionProvider", trt_options), "CUDAExecutionProvider"]

    sess = ort.InferenceSession(onnx_file, providers=providers)
    gpu = torch.cuda.get_device_name()
    print(f"== {engine} {precision} on {gpu}")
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
        rows.append([gpu, engine, precision, bs, f"{p50:.3f}", f"{p95:.3f}", f"{p99:.3f}", f"{img_s:.1f}"])

    # 2. accuracy on the same 9000 test images
    correct = 0
    for x, y in DataLoader(load_test_set(), batch_size=256, num_workers=8):
        out = sess.run(None, {"input": x.numpy()})[0]
        correct += (out.argmax(1) == y.numpy()).sum()
    top1 = 100 * correct / 9000
    print(f"top-1 accuracy: {top1:.2f}%")

    save_rows(rows, top1)


# ============================================================================
# TensorRT directly (no ONNX Runtime): needed for semi-structured pruning,
# because ONNX Runtime 1.14 has no option to turn on sparse Tensor Cores.
# ============================================================================
def build_engine(onnx_file, bs, semistructured):
    """Build a TensorRT FP16 engine for batches of 1 .. bs (tuned for bs)."""
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.INFO)      # INFO: also prints which layers use sparse math
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    with open(onnx_file, "rb") as f:
        if not parser.parse(f.read()):
            sys.exit(f"could not read {onnx_file}: {parser.get_error(0)}")
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    if semistructured:
        config.set_flag(trt.BuilderFlag.SPARSE_WEIGHTS)   # use the 2:4 zeros (sparse Tensor Cores)
    profile = builder.create_optimization_profile()
    profile.set_shape("input", (1, 3, 224, 224), (bs, 3, 224, 224), (bs, 3, 224, 224))
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    trt_engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    # return the engine too: it must stay alive as long as its context is used
    return trt_engine, trt_engine.create_execution_context()


def run_engine(context, x):
    """Run one batch x (float32, already on the GPU). Returns the logits, on the GPU."""
    y = torch.empty(x.shape[0], 1000, device="cuda")
    context.set_input_shape("input", tuple(x.shape))
    context.set_tensor_address("input", x.data_ptr())     # read the input from GPU memory
    context.set_tensor_address("logits", y.data_ptr())    # write the output to GPU memory
    context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    return y


def trtdirect(model_kind):
    """model_kind: "dense" (normal model) or "semistructured" (2:4 model, sparse on)."""
    semistructured = model_kind == "semistructured"
    onnx_file = ONNX_SEMI_FILE if semistructured else ONNX_FILE
    engine = "tensorrt-direct-semistructured" if semistructured else "tensorrt-direct"
    gpu = torch.cuda.get_device_name()
    print(f"== {engine} fp16 on {gpu}")
    rows = []

    # 1. latency and throughput, input already on the GPU (same as the PyTorch test).
    #    One engine per batch size, so each one is tuned for its batch size.
    for bs in [1, 8, 32, 128, 256]:
        trt_engine, context = build_engine(onnx_file, bs, semistructured)
        x = torch.randn(bs, 3, 224, 224, device="cuda")
        for _ in range(50):                             # warm-up, not counted
            run_engine(context, x)
        times = []
        for _ in range(300):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            run_engine(context, x)
            torch.cuda.synchronize()                    # wait for the GPU to finish
            times.append((time.perf_counter() - t0) * 1000)
        p50, p95, p99 = np.percentile(times, [50, 95, 99])
        img_s = bs * 1000 / p50
        print(f"bs={bs:>3}  p50={p50:.2f}ms  p95={p95:.2f}ms  p99={p99:.2f}ms  {img_s:.0f} img/s")
        rows.append([gpu, engine, "fp16", bs, f"{p50:.3f}", f"{p95:.3f}", f"{p99:.3f}", f"{img_s:.1f}"])

    # 2. accuracy on the same 9000 test images (with the batch-256 engine)
    correct = 0
    for x, y in DataLoader(load_test_set(), batch_size=256, num_workers=8):
        out = run_engine(context, x.cuda().contiguous())
        correct += (out.argmax(1).cpu() == y).sum().item()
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
        # e.g. "bench fp32" or "bench fp32 structured 30"
        kind = sys.argv[3] if len(sys.argv) > 3 else None
        pct = int(sys.argv[4]) if len(sys.argv) > 4 else 0
        bench(sys.argv[2], kind, pct)
    elif sys.argv[1] == "trt":
        trt(sys.argv[2])
    elif sys.argv[1] == "trtdirect":
        trtdirect(sys.argv[2])
    elif sys.argv[1] == "calibrate":
        calibrate()