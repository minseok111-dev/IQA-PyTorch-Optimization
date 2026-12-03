
import pandas as pd
import numpy as np
from pathlib import Path

RESULT_DIR = Path("benchmark_results")

FILES = [
    "final_batch5_fp32_summary.csv",
    "final_batch5_fp16_summary.csv",
    "topiq_all_batch5_fp32_summary.csv",
    "topiq_all_batch5_fp16_summary.csv"
]

def normalize(series, higher_is_better=True):
    values = pd.to_numeric(series, errors="coerce")

    min_value = values.min()
    max_value = values.max()

    if max_value == min_value:
        return pd.Series(1.0, index=series.index)

    result = (values - min_value) / (max_value - min_value)

    if not higher_is_better:
        result = 1 - result

    return result


def main():
    results = []

    for filename in FILES:
        path = RESULT_DIR / filename

        if not path.exists():
            print("파일 없음:", path)
            continue

        df = pd.read_csv(path)
        df["Source"] = filename
        results.append(df)

    if not results:
        print("분석할 CSV 파일이 없습니다.")
        return

    data = pd.concat(results, ignore_index=True)

    columns = [
        "Model",
        "Batch Size",
        "Precision",
        "Throughput",
        "Latency ms",
        "Peak GPU Memory MB",
        "PLCC",
        "SRCC"
    ]

    for col in columns:
        if col not in data.columns:
            raise ValueError(f"필요한 컬럼이 없습니다: {col}")

    numeric_columns = [
        "Throughput",
        "Latency ms",
        "Peak GPU Memory MB",
        "PLCC",
        "SRCC"
    ]

    for col in numeric_columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=numeric_columns).copy()

    # 성능 지표 정규화
    data["Speed Score"] = normalize(
        data["Throughput"], True
    )

    data["Latency Score"] = normalize(
        data["Latency ms"], False
    )

    data["Memory Score"] = normalize(
        data["Peak GPU Memory MB"], False
    )

    data["PLCC Score"] = normalize(
        data["PLCC"], True
    )

    data["SRCC Score"] = normalize(
        data["SRCC"], True
    )

    # 균형형 종합 점수
    data["Total Score"] = (
        data["PLCC Score"] * 0.35
        + data["SRCC Score"] * 0.35
        + data["Speed Score"] * 0.15
        + data["Latency Score"] * 0.075
        + data["Memory Score"] * 0.075
    ) * 100

    data = data.sort_values(
        "Total Score",
        ascending=False
    )

    print("\n========== 모델 성능 종합 순위 ==========")

    print(
        data[
            ["Model", "Precision", "Batch Size",
             "Throughput", "Latency ms",
             "PLCC", "SRCC", "Total Score"]
        ].to_string(index=False)
    )

    best_balanced = data.iloc[0]

    best_speed = data.loc[
        data["Throughput"].idxmax()
    ]

    data["Quality Score"] = (
        data["PLCC"] + data["SRCC"]
    ) / 2

    best_quality = data.loc[
        data["Quality Score"].idxmax()
    ]

    print("\n========== 자동 추천 결과 ==========")

    print("\n[균형형 추천]")
    print(best_balanced["Model"],
          best_balanced["Precision"])
    print("종합 점수:", round(
        best_balanced["Total Score"], 2
    ))

    print("\n[속도 우선 추천]")
    print(best_speed["Model"],
          best_speed["Precision"])
    print("처리량:", best_speed["Throughput"])

    print("\n[품질 예측 상관관계 우선 추천]")
    print(best_quality["Model"],
          best_quality["Precision"])
    print("PLCC:", best_quality["PLCC"])
    print("SRCC:", best_quality["SRCC"])

    output = RESULT_DIR / "model_recommendations.csv"

    data.to_csv(
        output,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n추천 결과 저장 완료:", output)


if __name__ == "__main__":
    main()
