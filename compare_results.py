
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

files = {
    "MUSIQ FP32": "benchmark_results/final_batch5_fp32_summary.csv",
    "MUSIQ FP16": "benchmark_results/final_batch5_fp16_summary.csv",
    "TOPIQ FP32": "benchmark_results/topiq_all_batch5_fp32_summary.csv",
    "TOPIQ FP16": "benchmark_results/topiq_all_batch5_fp16_summary.csv"
}

results = []

for name, path in files.items():
    df = pd.read_csv(path)
    row = df.iloc[0].to_dict()
    row["Configuration"] = name
    results.append(row)

data = pd.DataFrame(results)
data.to_csv(
    "benchmark_results/final_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

metrics = [
    ("Throughput", "Throughput", "images/sec"),
    ("Latency ms", "Latency", "ms"),
    ("Peak GPU Memory MB", "GPU Memory", "MB"),
    ("PLCC", "PLCC", ""),
    ("SRCC", "SRCC", "")
]

fig, axes = plt.subplots(3, 2, figsize=(14, 13))
axes = axes.flatten()

for i, (column, title, unit) in enumerate(metrics):
    values = data[column].astype(float)

    axes[i].bar(data["Configuration"], values)
    axes[i].set_title(title)
    axes[i].set_ylabel(unit)
    axes[i].tick_params(axis="x", rotation=20)
    axes[i].grid(axis="y", alpha=0.3)

    for j, value in enumerate(values):
        axes[i].text(j, value, f"{value:.3f}",
                     ha="center", va="bottom")

axes[-1].axis("off")

plt.tight_layout()
plt.savefig(
    "benchmark_results/final_comparison.png",
    dpi=200
)
plt.show()

print(data.to_string(index=False))
print("\n비교 결과 저장 완료!")
