
import argparse
import csv
import time
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
import pyiqa

from PIL import Image
from torchvision.transforms.functional import to_tensor
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm


def load_batch(paths):
    images = []

    for path in paths:
        with Image.open(path) as img:
            img = img.convert("RGB")
            images.append(to_tensor(img))

    return torch.stack(images)


def calculate_correlations(mos, scores):
    mos = np.asarray(mos, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)

    valid = np.isfinite(mos) & np.isfinite(scores)
    mos = mos[valid]
    scores = scores[valid]

    if len(mos) < 2 or np.std(mos) == 0 or np.std(scores) == 0:
        return np.nan, np.nan

    plcc = pearsonr(mos, scores).statistic
    srcc = spearmanr(mos, scores).statistic

    return float(plcc), float(srcc)


def main():
    parser = argparse.ArgumentParser(
        description="TID2013 topiq_nr Evaluation"
    )

    parser.add_argument(
        "--dataset",
        default="datasets/tid2013"
    )

    parser.add_argument(
        "--metadata",
        default="datasets/meta_info/meta_info_TID2013Dataset.csv"
    )

    parser.add_argument(
        "--split_col",
        default="ratio802_seed123_split_01"
    )

    parser.add_argument(
        "--split",
        choices=["all", "train", "val", "unassigned"],
        default="all"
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
        default=1
    )

    parser.add_argument(
        "--output",
        default="benchmark_results/tid2013_batch5_fp32.csv"
    )

    args = parser.parse_args()

    if args.batch_size < 1 or args.repeats < 1:
        raise ValueError("Batch size와 repeats는 1 이상이어야 합니다.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if args.fp16 and device.type != "cuda":
        raise RuntimeError("FP16은 CUDA GPU에서만 가능합니다.")

    print("=" * 50)
    print("TID2013 topiq_nr 평가 시작")
    print("=" * 50)

    print("GPU:", torch.cuda.get_device_name(0)
          if device.type == "cuda" else "CPU")

    # 메타데이터 읽기
    df = pd.read_csv(args.metadata)

    required = ["dist_name", "ref_name", "mos", args.split_col]

    for col in required:
        if col not in df.columns:
            raise ValueError(f"메타데이터 컬럼이 없습니다: {col}")

    # 이미지 경로 검색
    root = Path(args.dataset)

    image_map = {
        p.name.lower(): p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in [".bmp", ".png", ".jpg", ".jpeg"]
    }

    df["image_path"] = df["dist_name"].astype(str).str.lower()
    df["image_path"] = df["image_path"].map(image_map)

    missing = df["image_path"].isna().sum()

    if missing:
        raise RuntimeError(
            f"왜곡 이미지 {missing}장을 찾지 못했습니다."
        )

    # 분할 선택
    if args.split == "train":
        df = df[df[args.split_col] == "train"].copy()

    elif args.split == "val":
        df = df[df[args.split_col] == "val"].copy()

    elif args.split == "unassigned":
        df = df[df[args.split_col].isna()].copy()

    df = df.reset_index(drop=True)

    if len(df) == 0:
        raise RuntimeError("평가할 이미지가 없습니다.")

    paths = df["image_path"].tolist()
    mos_values = df["mos"].to_numpy(dtype=np.float64)

    print("평가 분할:", args.split)
    print("평가 이미지:", len(paths))
    print("Batch Size:", args.batch_size)
    print("Precision:", "FP16" if args.fp16 else "FP32")

    # topiq_nr 모델 로딩
    print("\ntopiq_nr 모델 로딩 중...")

    model = pyiqa.create_metric(
        "topiq_nr",
        metric_mode="NR",
        device=device
    )

    model.eval()

    print("topiq_nr 모델 로딩 완료")

    # 배치 추론 함수
    def run_batch(batch):
        batch = batch.to(device)

        context = (
            torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            )
            if args.fp16
            else nullcontext()
        )

        with torch.inference_mode():
            with context:
                output = model(batch)

        return output.detach().float().reshape(-1).cpu().numpy()

    # 워밍업
    print("\nGPU 워밍업 중...")

    warmup_paths = paths[:min(args.batch_size, len(paths))]
    warmup_images = load_batch(warmup_paths)

    for _ in range(args.warmup):
        run_batch(warmup_images)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    # 전체 이미지 평가
    print("\n전체 이미지 평가 시작...")

    all_scores = []
    elapsed_times = []

    for repeat in range(args.repeats):

        current_scores = []

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        for i in tqdm(
            range(0, len(paths), args.batch_size),
            desc=f"Repeat {repeat + 1}"
        ):
            batch_paths = paths[i:i + args.batch_size]

            images = load_batch(batch_paths)
            scores = run_batch(images)

            current_scores.extend(scores.tolist())

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        elapsed_times.append(elapsed)

        if repeat == 0:
            all_scores = current_scores

    # 성능 계산
    avg_time = float(np.mean(elapsed_times))
    std_time = float(np.std(elapsed_times))

    total = len(paths)

    latency = avg_time / total * 1000
    throughput = total / avg_time

    peak_memory = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0
    )

    scores = np.asarray(all_scores, dtype=np.float64)

    # 전체 품질 상관관계
    all_plcc, all_srcc = calculate_correlations(
        mos_values, scores
    )

    # Train / Validation / 미지정 그룹 분석
    split_values = df[args.split_col].fillna("unassigned").to_numpy()

    group_results = {}

    for group in ["train", "val", "unassigned"]:
        mask = split_values == group

        if mask.sum() > 1:
            plcc, srcc = calculate_correlations(
                mos_values[mask],
                scores[mask]
            )

            group_results[group] = {
                "count": int(mask.sum()),
                "plcc": plcc,
                "srcc": srcc
            }

    # Train 그룹으로 선형 보정 후 미지정 그룹 RMSE
    calibrated_rmse = np.nan
    calibration_slope = np.nan
    calibration_intercept = np.nan

    train_mask = split_values == "train"
    test_mask = split_values == "unassigned"

    if train_mask.sum() >= 2 and test_mask.sum() >= 1:
        calibration_slope, calibration_intercept = np.polyfit(
            scores[train_mask],
            mos_values[train_mask],
            1
        )

        calibrated_predictions = (
            calibration_slope * scores[test_mask]
            + calibration_intercept
        )

        calibrated_rmse = float(np.sqrt(np.mean(
            (mos_values[test_mask] - calibrated_predictions) ** 2
        )))

    # 결과 출력
    print("\n" + "=" * 50)
    print("최종 성능 결과")
    print("=" * 50)

    print("모델: topiq_nr")
    print("GPU:", device)
    print("Batch Size:", args.batch_size)
    print("Precision:", "FP16" if args.fp16 else "FP32")
    print("이미지 수:", total)

    print(f"평균 처리 시간: {avg_time:.4f} sec")
    print(f"시간 표준편차: {std_time:.6f} sec")
    print(f"Latency: {latency:.4f} ms")
    print(f"Throughput: {throughput:.2f} images/sec")
    print(f"Peak GPU Memory: {peak_memory:.2f} MB")

    print(f"\n전체 PLCC: {all_plcc:.6f}")
    print(f"전체 SRCC: {all_srcc:.6f}")

    for group, result in group_results.items():
        print(f"\n{group.upper()} ({result['count']}장)")
        print(f"PLCC: {result['plcc']:.6f}")
        print(f"SRCC: {result['srcc']:.6f}")

    if np.isfinite(calibrated_rmse):
        print("\n미지정 그룹 선형 보정 RMSE:", calibrated_rmse)
        print("보정 기울기:", calibration_slope)
        print("보정 절편:", calibration_intercept)

    # 이미지별 CSV
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    result_df = df[
        ["ref_name", "dist_name", "mos", args.split_col]
    ].copy()

    result_df["topiq_nr_score"] = scores

    result_df.to_csv(
        output,
        index=False,
        encoding="utf-8-sig"
    )

    # 성능 요약 CSV
    summary_path = output.with_name(
        output.stem + "_summary.csv"
    )

    summary = {
        "Model": "topiq_nr",
        "Batch Size": args.batch_size,
        "Precision": "FP16" if args.fp16 else "FP32",
        "Images": total,
        "Average Time": avg_time,
        "Std Time": std_time,
        "Latency ms": latency,
        "Throughput": throughput,
        "Peak GPU Memory MB": peak_memory,
        "PLCC": all_plcc,
        "SRCC": all_srcc,
        "Unassigned Calibrated RMSE": calibrated_rmse
    }

    pd.DataFrame([summary]).to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n이미지별 결과:", output)
    print("성능 요약:", summary_path)
    print("\n평가 완료!")


if __name__ == "__main__":
    main()
