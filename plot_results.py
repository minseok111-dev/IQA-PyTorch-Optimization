
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

root = Path("benchmark_results")

files = [
    "final_baseline_summary.csv",
    "final_batch1_fp16_summary.csv",
    "final_batch5_fp32_summary.csv",
    "final_batch5_fp16_summary.csv"
]

data = []

for file in files:
    df = pd.read_csv(root / file)
    data.append(df.iloc[0])

df = pd.DataFrame(data)

labels = [
    "Batch1 FP32",
    "Batch1 FP16",
    "Batch5 FP32",
    "Batch5 FP16"
]

metrics = [
    ("Throughput", "Throughput (images/sec)"),
    ("Latency ms", "Latency (ms)"),
    ("Peak GPU Memory MB", "GPU Memory (MB)"),
    ("PLCC", "PLCC")
]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, (column, title) in zip(axes.flat, metrics):
    values = df[column].values
    bars = ax.bar(labels, values)

    ax.set_title(title)
    ax.set_ylabel(title)
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}",
            ha="center",
            va="bottom"
        )

plt.suptitle("MUSIQ IQA Optimization Performance Comparison")
plt.tight_layout()

plt.savefig(
    root / "final_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("그래프 저장 완료:", root / "final_comparison.png")
