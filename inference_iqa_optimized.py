import argparse
import csv
import glob
import os
import time
from pathlib import Path
from contextlib import nullcontext

import torch
import pyiqa
import numpy as np

from PIL import Image
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm


def load_images(image_paths, device):
    images = []

    for path in image_paths:
        with Image.open(path) as img:
            img = img.convert("RGB")
            images.append(to_tensor(img))

    return torch.stack(images).to(device)


def get_batches(images, batch_size):
    for start in range(0, len(images), batch_size):
        yield images[start:start + batch_size]


def inference(model, images, batch_size, use_fp16, device):

    scores = []

    with torch.inference_mode():

        for batch in get_batches(images, batch_size):

            if use_fp16:
                context = torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                )
            else:
                context = nullcontext()

            with context:
                output = model(batch)

            scores.extend(
                output.detach().float().reshape(-1).cpu().tolist()
            )

    return scores


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():

    parser = argparse.ArgumentParser(
        description="Optimized IQA-PyTorch MUSIQ inference"
    )

    parser.add_argument(
        "-t", "--target",
        type=str,
        required=True
    )

    parser.add_argument(
        "-m", "--metric_name",
        type=str,
        default="musiq"
    )

    parser.add_argument(
        "--metric_mode",
        type=str,
        default="NR"
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=5
    )

    parser.add_argument(
        "--fp16",
        action="store_true"
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=3
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=20
    )

    parser.add_argument(
        "--save_file",
        type=str,
        default=None
    )

    parser.add_argument(
        "-v", "--verbose",
        action="store_true"
    )

    args = parser.parse_args()

    if args.batch_size < 1 or args.repeats < 1:
        raise ValueError("Batch size와 repeats는 1 이상이어야 합니다.")

    if args.warmup < 0:
        raise ValueError("Warmup은 0 이상이어야 합니다.")

    if args.metric_name.lower() != "musiq":
        raise ValueError("이 최적화 버전은 MUSIQ 전용입니다.")

    if args.metric_mode.upper() != "NR":
        raise ValueError("MUSIQ 최적화 버전은 NR 모드만 지원합니다.")

    device = args.device or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU를 사용할 수 없습니다.")

    if args.fp16 and not device.startswith("cuda"):
        raise RuntimeError("FP16은 CUDA GPU에서만 사용할 수 있습니다.")

    # GPU 설정
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
        print("GPU:", torch.cuda.get_device_name(0))

    # 이미지 경로 확인
    extensions = ["*.bmp", "*.png", "*.jpg", "*.jpeg"]

    if os.path.isfile(args.target):
        image_paths = [args.target]
    else:
        image_paths = []

        for ext in extensions:
            image_paths.extend(
                glob.glob(os.path.join(args.target, ext))
            )

        image_paths = sorted(image_paths)

    if not image_paths:
        raise RuntimeError("입력 이미지를 찾을 수 없습니다.")

    print("이미지 개수:", len(image_paths))

    # 이미지 로딩
    print("\n이미지 로딩 중...")

    images = load_images(image_paths, device)

    print("이미지 크기:", tuple(images.shape))

    # 모델 생성
    print("\nMUSIQ 모델 로딩 중...")

    model = pyiqa.create_metric(
        args.metric_name,
        metric_mode="NR",
        device=device
    )

    model.eval()

    print("MUSIQ 모델 로딩 완료")

    # GPU 메모리 초기화
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    # 워밍업
    print("\nGPU 워밍업 중...")

    for _ in range(args.warmup):
        inference(
            model,
            images,
            args.batch_size,
            args.fp16,
            device
        )

    synchronize()

    # 성능 측정
    print("\n성능 측정 시작")

    elapsed_times = []
    final_scores = []

    for repeat in tqdm(range(args.repeats), desc="Benchmark"):

        synchronize()
        start_time = time.perf_counter()

        scores = inference(
            model,
            images,
            args.batch_size,
            args.fp16,
            device
        )

        synchronize()

        elapsed = time.perf_counter() - start_time

        elapsed_times.append(elapsed)

        if repeat == 0:
            final_scores = scores

    # 성능 계산
    avg_time = float(np.mean(elapsed_times))
    std_time = float(np.std(elapsed_times))

    total_images = len(image_paths)

    latency = avg_time / total_images
    throughput = total_images / avg_time

    if device.startswith("cuda"):
        peak_memory = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
        )
    else:
        peak_memory = 0

    avg_score = float(np.mean(final_scores))

    # 결과 출력
    print("\n========== 최종 성능 결과 ==========")

    print("모델:", args.metric_name)
    print("GPU:", device)
    print("Batch Size:", args.batch_size)
    print("Precision:", "FP16" if args.fp16 else "FP32")
    print("이미지 개수:", total_images)

    print(f"평균 처리 시간: {avg_time:.6f} sec")
    print(f"시간 표준편차: {std_time:.6f} sec")
    print(f"이미지당 지연 시간: {latency * 1000:.3f} ms")
    print(f"처리량: {throughput:.2f} images/sec")
    print(f"최대 GPU 메모리: {peak_memory:.2f} MB")
    print(f"평균 MUSIQ 점수: {avg_score:.6f}")

    print("\n========== 이미지별 점수 ==========")

    for path, score in zip(image_paths, final_scores):
        print(f"{os.path.basename(path)}: {score:.6f}")

    # CSV 저장
    if args.save_file:

        save_path = Path(args.save_file)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        with open(
            save_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            writer = csv.writer(f)

            writer.writerow(["Image", "MUSIQ Score"])

            for path, score in zip(image_paths, final_scores):
                writer.writerow([
                    os.path.basename(path),
                    score
                ])

        print("\n이미지별 결과 저장:", save_path)

        summary_path = save_path.with_name(
            save_path.stem + "_summary.csv"
        )

        with open(
            summary_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "Model",
                "Batch Size",
                "Precision",
                "Average Time",
                "Std Time",
                "Latency ms",
                "Throughput",
                "Peak GPU Memory",
                "Average MUSIQ Score"
            ])

            writer.writerow([
                args.metric_name,
                args.batch_size,
                "FP16" if args.fp16 else "FP32",
                avg_time,
                std_time,
                latency * 1000,
                throughput,
                peak_memory,
                avg_score
            ])

        print("성능 요약 저장:", summary_path)

    if args.verbose and device.startswith("cuda"):
        print("\n========== GPU 메모리 정보 ==========")
        print(torch.cuda.memory_summary())

    print("\n최적화 추론 완료!")


if __name__ == "__main__":
    main()
