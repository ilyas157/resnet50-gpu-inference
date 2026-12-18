# Make pictures from results/results.csv, one set per GPU
#   python plot.py   -> results/results_<gpu>.png  (precisions + engines)
#                    -> results/pruning_<gpu>.png  (pruning, if there are pruning rows)
import pandas as pd
import matplotlib
matplotlib.use("Agg")                     # no screen needed (login node)
import matplotlib.pyplot as plt

all_rows = pd.read_csv("results/results.csv")
all_rows["version"] = all_rows["engine"] + " " + all_rows["precision"]   # e.g. "pytorch fp16"

# one fixed color per version, in the order they appear in the CSV
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def style(ax):
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


for gpu in all_rows["gpu"].unique():
    df = all_rows[all_rows["gpu"] == gpu]
    short = gpu.lower().replace("nvidia", "").strip().replace(" ", "-")   # e.g. "a100-pcie-40gb"

    # ========================================================================
    # Picture 1: precisions and engines (no pruning rows)
    # ========================================================================
    main = df[~df["engine"].str.contains("prune|structured")]
    versions = list(dict.fromkeys(main["version"]))
    color = {v: COLORS[i] for i, v in enumerate(versions)}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"ResNet-50 inference on {gpu}", fontsize=14)

    # 1. Real-time case: latency at batch 1 (lower is better)
    b1 = main[main["batch"] == 1]
    ax1.barh(b1["version"], b1["p50_ms"], color=[color[v] for v in b1["version"]], height=0.6)
    for y, (p50, p99) in enumerate(zip(b1["p50_ms"], b1["p99_ms"])):
        ax1.text(p50, y, f"  {p50:.2f} ms (p99 {p99:.2f})", va="center", fontsize=9)
    ax1.invert_yaxis()                        # first version at the top
    ax1.set_xlabel("latency p50 at batch 1 (ms) - lower is better")
    ax1.set_title("Real-time: one image")
    ax1.set_xlim(0, b1["p50_ms"].max() * 1.6)  # room for the labels

    # 2. Throughput vs batch size (higher is better)
    for v in versions:
        d = main[main["version"] == v]
        ax2.plot(d["batch"], d["img_s"], marker="o", linewidth=2, color=color[v], label=v)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1, 8, 32, 128, 256])
    ax2.set_xticklabels(["1", "8", "32", "128", "256"])
    ax2.set_xlabel("batch size")
    ax2.set_ylabel("images / second - higher is better")
    ax2.set_title("Throughput")
    ax2.legend(frameon=False)

    # 3. Trade-off: accuracy vs throughput at batch 256 (same colors as the legend)
    b256 = main[main["batch"] == 256]
    for v, x, y in zip(b256["version"], b256["img_s"], b256["top1"]):
        ax3.scatter(x, y, s=80, color=color[v], label=v)
    ax3.set_xlabel("images / second at batch 256")
    ax3.set_ylabel("top-1 accuracy (%)")
    ax3.set_title("Trade-off: speed vs accuracy")
    ax3.set_ylim(b256["top1"].min() - 2, b256["top1"].max() + 1)
    ax3.legend(frameon=False, fontsize=9, loc="lower left")

    for ax in (ax1, ax2, ax3):
        style(ax)
    plt.tight_layout()
    plt.savefig(f"results/results_{short}.png", dpi=150)
    plt.close()
    print(f"saved results/results_{short}.png")

    # ========================================================================
    # Picture 2: pruning (FP32), compared with the unpruned FP32 baseline = 0 %
    # ========================================================================
    p = df[(df["precision"] == "fp32")
           & df["engine"].str.match(r"pytorch(-s?prune\d+|-semistructured)?$")].copy()
    if not p["engine"].str.contains("prune|structured").any():
        continue
    p["pct"] = p["engine"].str.extract(r"prune(\d+)", expand=False).fillna(0).astype(int)
    p.loc[p["engine"] == "pytorch-semistructured", "pct"] = 50     # 2:4 = always 50 %

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle(f"Pruning of ResNet-50 (PyTorch FP32, no retraining) on {gpu}", fontsize=13)
    kinds = [("unstructured (weights set to 0)", r"pytorch(-prune\d+)?$", COLORS[0]),
             ("structured (filters removed)", r"pytorch(-sprune\d+)?$", COLORS[1]),
             ("semi-structured (2 of every 4 set to 0)", r"pytorch(-semistructured)?$", COLORS[2])]
    for label, pattern, c in kinds:
        k = p[p["engine"].str.match(pattern)]
        if not k["engine"].str.contains("prune|structured").any():
            continue                          # this kind was not run
        b1 = k[k["batch"] == 1].sort_values("pct")
        b256 = k[k["batch"] == 256].sort_values("pct")
        a1.plot(b1["pct"], b1["top1"], marker="o", linewidth=2, color=c, label=label)
        a2.plot(b1["pct"], b1["p50_ms"], marker="o", linewidth=2, color=c, label=label)
        a3.plot(b256["pct"], b256["img_s"], marker="o", linewidth=2, color=c, label=label)

    a1.set_ylabel("top-1 accuracy (%)")
    a1.set_title("Accuracy")
    a1.set_ylim(0, 100)
    a2.set_ylabel("latency p50 at batch 1 (ms)")
    a2.set_title("Real-time: batch 1")
    a2.set_ylim(0, p[p["batch"] == 1]["p50_ms"].max() * 1.5)
    a3.set_ylabel("images / second at batch 256")
    a3.set_title("Throughput: batch 256")
    a3.set_ylim(0, p[p["batch"] == 256]["img_s"].max() * 1.3)
    for ax in (a1, a2, a3):
        ax.set_xlabel("pruned (%)")
        ax.legend(frameon=False, fontsize=9)
        style(ax)
    plt.tight_layout()
    plt.savefig(f"results/pruning_{short}.png", dpi=150)
    plt.close()
    print(f"saved results/pruning_{short}.png")
