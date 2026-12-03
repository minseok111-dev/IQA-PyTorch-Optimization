
import os
import csv
import time
import torch
import pyiqa
import numpy as np

from pathlib import Path
from PIL import Image
from torchvision.transforms.functional import to_tensor


# =====================================
# 기본 설정
# =====================================

IMAGE_DIR = Path("ResultsCalibra/dist_dir")
RESULT_DIR = Path("benchmark_results")

RESULT_DIR.mkdir(exist_ok=True)

DEVICE = "cuda"
METRIC_NAME = "musiq"

REPEATS = 20
BATCH_SIZES = [1, 2, 4, 5]


# =====================================
# GPU 설정
# =====================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU를 찾을 수 없습니다.")

print("GPU:", torch.cuda.get_device_name(0))

torch.backends.cudnn.benchmark = True


# =====================================
# 이미지 불러오기
# =====================================

image_paths = sorted([
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in [".bmp", ".png", ".jpg", ".jpeg"]
])

if len(image_paths) == 0:
    raise RuntimeError("이미지를 찾을 수 없습니다.")

images = []

for path in image_paths:

    with Image.open(path) as img:
        img = img.convert("RGB")
        tensor = to_tensor(img)

    images.append(tensor)

image_names = [p.name for p in image_paths]

image_tensor = torch.stack(images).to(DEVICE)

print("이미지 개수:", len(images))
print("이미지 크기:", tuple(image_tensor.shape))


# =====================================
# MUSIQ 모델 생성
# =====================================

print("\nMUSIQ 모델 로딩 중...")

model = pyiqa.create_metric(
    METRIC_NAME,
    device=DEVICE
)

model.eval()

print("MUSIQ 모델 로딩 완료")


# =====================================
# CUDA 동기화
# =====================================

def synchronize():
    torch.cuda.synchronize()


# =====================================
# 성능 측정 함수
# =====================================

def benchmark(batch_size, use_fp16):

    all_scores = []

    # 워밍업
    with torch.inference_mode():

        for start in range(0, len(images), batch_size):

            batch = image_tensor[start:start + batch_size]

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_fp16
            ):
                model(batch)

    synchronize()

    # GPU 메모리 초기화
    torch.cuda.reset_peak_memory_stats()

    elapsed_times = []

    # 반복 측정
    with torch.inference_mode():

        for repeat in range(REPEATS):

            scores = []

            synchronize()
            start_time = time.perf_counter()

            for start in range(0, len(images), batch_size):

                batch = image_tensor[start:start + batch_size]

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=use_fp16
                ):
                    output = model(batch)

                scores.extend(
                    output.detach().float().reshape(-1).cpu().tolist()
                )

            synchronize()

            elapsed = time.perf_counter() - start_time

            elapsed_times.append(elapsed)

            if repeat == 0:
                all_scores = scores

    avg_time = float(np.mean(elapsed_times))
    std_time = float(np.std(elapsed_times))

    total_images = len(images)

    throughput = total_images / avg_time

    latency = avg_time / total_images

    peak_memory = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
    )

    return {
        "batch_size": batch_size,
        "precision": "FP16" if use_fp16 else "FP32",
        "avg_time": avg_time,
        "std_time": std_time,
        "latency": latency,
        "throughput": throughput,
        "peak_memory": peak_memory,
        "scores": all_scores
    }


# =====================================
# 실험 실행
# =====================================

results = []

for batch_size in BATCH_SIZES:

    for use_fp16 in [False, True]:

        print(
            f"\n실험 시작: Batch={batch_size}, "
            f"Precision={'FP16' if use_fp16 else 'FP32'}"
        )

        result = benchmark(batch_size, use_fp16)

        results.append(result)

        print("평균 처리 시간:", round(result["avg_time"], 5), "초")
        print("이미지당 시간:", round(result["latency"], 5), "초")
        print("처리량:", round(result["throughput"], 2), "images/sec")
        print("최대 GPU 메모리:", round(result["peak_memory"], 2), "MB")


# =====================================
# 결과 CSV 저장
# =====================================

csv_path = RESULT_DIR / "optimization_results.csv"

with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Batch Size",
        "Precision",
        "Average Time",
        "Std Time",
        "Latency",
        "Throughput",
        "Peak GPU Memory"
    ])

    for r in results:

        writer.writerow([
            r["batch_size"],
            r["precision"],
            r["avg_time"],
            r["std_time"],
            r["latency"],
            r["throughput"],
            r["peak_memory"]
        ])


# =====================================
# 최종 결과 출력
# =====================================

print("\n========== 최종 성능 비교 ==========")

for r in results:

    print(
        f"Batch={r['batch_size']} | "
        f"{r['precision']} | "
        f"Time={r['avg_time']:.5f}s | "
        f"FPS={r['throughput']:.2f} | "
        f"VRAM={r['peak_memory']:.2f}MB"
    )


# =====================================
# 품질 점수 비교
# =====================================

print("\n========== MUSIQ 점수 비교 ==========")

for r in results:

    print(
        r["batch_size"],
        r["precision"],
        np.round(r["scores"], 4)
    )

print("\n결과 저장 완료:", csv_path)
