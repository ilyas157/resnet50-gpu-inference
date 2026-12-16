# ResNet-50 baseline.
#   python resnet.py download      (login node: gets data + weights)
#   python resnet.py bench fp32    (GPU node)
#   python resnet.py bench tf32    (GPU node)
import os, sys, time, tarfile
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.models import resnet50, ResNet50_Weights

os.environ.setdefault("TORCH_HOME", "models")          # weights saved in ./models
DATA = "data/imagenetv2-matched-frequency-format-val"
WEIGHTS = ResNet50_Weights.IMAGENET1K_V2


def load_test_set():
    ds = datasets.ImageFolder(DATA, transform=WEIGHTS.transforms())
    # Folder names "0".."999" are the real labels, but ImageFolder sorts them
    # as text ("0","1","10","100",...). So we fix the labels:
    ds.samples = [(path, int(ds.classes[label])) for path, label in ds.samples]
    # 10 images per class: keep the 1st of each class for INT8 later, test on the 9 others
    return Subset(ds, [i for i in range(len(ds)) if i % 10 != 0])


def download():
    from huggingface_hub import hf_hub_download
    tar = hf_hub_download("vaishaal/ImageNetV2", "imagenetv2-matched-frequency.tar.gz",
                          repo_type="dataset", local_dir="data")
    tarfile.open(tar).extractall("data")
    resnet50(weights=WEIGHTS)                           # downloads the weights
    print("test images:", len(load_test_set()), "(expect 9000)")


def bench(precision):
    tf32 = precision == "tf32"
    torch.backends.cudnn.allow_tf32 = False # real FP32 for convolutions
    torch.backends.cuda.matmul.allow_tf32 = False   # real FP32 for the last layer
    model = resnet50(weights=WEIGHTS).eval().cuda()

    with torch.inference_mode():
        # 1. latency and throughput, input already on the GPU
        for bs in [1, 8, 32, 128, 256]:
            x = torch.randn(bs, 3, 224, 224, device="cuda")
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
            print(f"bs={bs:>3}  p50={p50:.2f}ms  p95={p95:.2f}ms  p99={p99:.2f}ms  "
                  f"{bs * 1000 / p50:.0f} img/s")

        # 2. accuracy on the 9000 test images
        correct = 0
        for x, y in DataLoader(load_test_set(), batch_size=256, num_workers=8):
            correct += (model(x.cuda()).argmax(1).cpu() == y).sum().item()
        print(f"top-1 accuracy: {100 * correct / 9000:.2f}%")


if __name__ == "__main__":
    download() if sys.argv[1] == "download" else bench(sys.argv[2])
