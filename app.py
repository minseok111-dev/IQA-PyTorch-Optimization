
import streamlit as st
import torch
import pyiqa
import time
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from torchvision.transforms.functional import to_tensor


st.set_page_config(
    page_title="AI Image Quality Analyzer",
    page_icon="🖼️",
    layout="wide"
)


# 그래프 글꼴 설정
plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# 모델 로딩
@st.cache_resource
def load_models(device):
    musiq = pyiqa.create_metric(
        "musiq",
        metric_mode="NR",
        device=device
    )

    topiq = pyiqa.create_metric(
        "topiq_nr",
        metric_mode="NR",
        device=device
    )

    musiq.eval()
    topiq.eval()

    return musiq, topiq


# 품질 등급 판정
def classify_musiq(score):
    if score < 20:
        return "불량"
    elif score < 40:
        return "주의"
    elif score < 60:
        return "보통"
    elif score < 80:
        return "양호"
    return "우수"


def classify_topiq(score):
    if score < 0.2:
        return "불량"
    elif score < 0.4:
        return "주의"
    elif score < 0.6:
        return "보통"
    elif score < 0.8:
        return "양호"
    return "우수"


# GPU 워밍업
def warmup_model(model, image, device):
    tensor = to_tensor(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        for _ in range(3):
            model(tensor)

    if device.startswith("cuda"):
        torch.cuda.synchronize()


# 이미지 평가
def evaluate_model(model, image, device, repeats=3):

    tensor = to_tensor(image).unsqueeze(0).to(device)

    if device.startswith("cuda"):
        torch.cuda.synchronize()

        baseline_memory = torch.cuda.memory_allocated()

        torch.cuda.reset_peak_memory_stats()

    scores = []
    times = []

    with torch.inference_mode():

        for _ in range(repeats):

            if device.startswith("cuda"):
                torch.cuda.synchronize()

            start = time.perf_counter()

            score = model(tensor)

            if device.startswith("cuda"):
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - start

            scores.append(
                float(score.detach().float().reshape(-1)[0].cpu())
            )

            times.append(elapsed * 1000)

    if device.startswith("cuda"):

        memory = (
            torch.cuda.max_memory_allocated() - baseline_memory
        ) / (1024 ** 2)

    else:
        memory = 0

    return (
        float(pd.Series(scores).median()),
        float(pd.Series(times).median()),
        float(memory)
    )


# 제목
st.title("🖼️ AI Image Quality Analyzer")

st.markdown(
    "### MUSIQ와 TOPIQ-NR 기반 AI 이미지 품질 평가 및 추론 성능 최적화 시스템"
)

st.caption(
    "이미지 품질 분석 · 모델 성능 비교 · GPU 메모리 측정 · 결과 저장"
)

st.divider()


# 실행 장치
device = "cuda" if torch.cuda.is_available() else "cpu"

device_name = (
    torch.cuda.get_device_name(0)
    if device == "cuda"
    else "CPU"
)

st.info(f"🖥️ 실행 장치: {device_name}")


# 이미지 업로드
uploaded_files = st.file_uploader(
    "품질을 평가할 이미지를 업로드하세요.",
    type=["jpg", "jpeg", "png", "bmp"],
    accept_multiple_files=True
)


if uploaded_files:

    images = []

    for file in uploaded_files:

        image = Image.open(file).convert("RGB")

        images.append({
            "name": file.name,
            "image": image
        })

    st.subheader(f"📷 업로드 이미지 ({len(images)}장)")

    cols = st.columns(min(len(images), 4))

    for i, item in enumerate(images):

        with cols[i % len(cols)]:

            st.image(
                item["image"],
                caption=f"이미지 {i + 1}",
                use_container_width=True
            )

    st.divider()

    if st.button(
        "🚀 전체 이미지 품질 평가 시작",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner("AI 모델 로딩 중..."):

                musiq, topiq = load_models(device)

            # 워밍업
            status = st.empty()

            status.info("모델 워밍업 진행 중...")

            warmup_model(musiq, images[0]["image"], device)
            warmup_model(topiq, images[0]["image"], device)

            results = []

            progress = st.progress(0)

            # 전체 이미지 평가
            for i, item in enumerate(images):

                image = item["image"]

                status.write(
                    f"이미지 {i + 1}/{len(images)} 평가 중: {item['name']}"
                )

                musiq_score, musiq_time, musiq_memory = (
                    evaluate_model(musiq, image, device)
                )

                topiq_score, topiq_time, topiq_memory = (
                    evaluate_model(topiq, image, device)
                )

                results.append({

                    "이미지": f"이미지 {i + 1}",

                    "파일명": item["name"],

                    "MUSIQ 점수": musiq_score,

                    "MUSIQ 등급": classify_musiq(musiq_score),

                    "MUSIQ 시간(ms)": musiq_time,

                    "MUSIQ 메모리(MB)": musiq_memory,

                    "TOPIQ 점수": topiq_score,

                    "TOPIQ 등급": classify_topiq(topiq_score),

                    "TOPIQ 시간(ms)": topiq_time,

                    "TOPIQ 메모리(MB)": topiq_memory

                })

                progress.progress((i + 1) / len(images))

            status.success("전체 이미지 평가 완료!")

            df = pd.DataFrame(results)

            # 평균값 계산
            musiq_avg_score = df["MUSIQ 점수"].mean()
            topiq_avg_score = df["TOPIQ 점수"].mean()

            musiq_avg_time = df["MUSIQ 시간(ms)"].mean()
            topiq_avg_time = df["TOPIQ 시간(ms)"].mean()

            musiq_avg_memory = df["MUSIQ 메모리(MB)"].mean()
            topiq_avg_memory = df["TOPIQ 메모리(MB)"].mean()

            # 전체 통계
            st.divider()

            st.header("📊 전체 평가 통계")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "평가 이미지 수",
                f"{len(df)}장"
            )

            col2.metric(
                "MUSIQ 평균 점수",
                f"{musiq_avg_score:.2f}"
            )

            col3.metric(
                "TOPIQ 평균 점수",
                f"{topiq_avg_score:.4f}"
            )

            col4.metric(
                "평균 처리 시간",
                f"{(musiq_avg_time + topiq_avg_time) / 2:.2f} ms"
            )

            # 품질 등급 결과
            st.divider()

            st.header("🏆 모델별 품질 평가 결과")

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("MUSIQ")

                st.metric(
                    "평균 품질 점수",
                    f"{musiq_avg_score:.4f}"
                )

                st.metric(
                    "평균 추론 시간",
                    f"{musiq_avg_time:.2f} ms"
                )

                st.metric(
                    "평균 추가 GPU 메모리",
                    f"{musiq_avg_memory:.2f} MB"
                )

            with col2:

                st.subheader("TOPIQ-NR")

                st.metric(
                    "평균 품질 점수",
                    f"{topiq_avg_score:.4f}"
                )

                st.metric(
                    "평균 추론 시간",
                    f"{topiq_avg_time:.2f} ms"
                )

                st.metric(
                    "평균 추가 GPU 메모리",
                    f"{topiq_avg_memory:.2f} MB"
                )

            # 이미지별 평가 결과
            st.divider()

            st.header("📋 이미지별 평가 결과")

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            # 품질 점수 그래프
            st.divider()

            st.header("📈 이미지별 품질 점수 분석")

            x = range(len(df))

            fig, axes = plt.subplots(1, 2, figsize=(14, 5))

            axes[0].bar(
                [f"이미지 {i+1}" for i in x],
                df["MUSIQ 점수"]
            )

            axes[0].set_title("MUSIQ 품질 점수")
            axes[0].set_ylabel("Quality Score")
            axes[0].set_ylim(bottom=0)
            axes[0].tick_params(axis="x", rotation=30)
            axes[0].grid(axis="y", alpha=0.3)

            axes[1].bar(
                [f"이미지 {i+1}" for i in x],
                df["TOPIQ 점수"]
            )

            axes[1].set_title("TOPIQ-NR 품질 점수")
            axes[1].set_ylabel("Quality Score")
            axes[1].set_ylim(bottom=0)
            axes[1].tick_params(axis="x", rotation=30)
            axes[1].grid(axis="y", alpha=0.3)

            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            # 추론 시간 비교
            st.divider()

            st.header("⚡ 모델별 추론 속도 비교")

            fig, ax = plt.subplots(figsize=(11, 5))

            positions = list(range(len(df)))
            width = 0.35

            ax.bar(
                [p - width / 2 for p in positions],
                df["MUSIQ 시간(ms)"],
                width,
                label="MUSIQ"
            )

            ax.bar(
                [p + width / 2 for p in positions],
                df["TOPIQ 시간(ms)"],
                width,
                label="TOPIQ-NR"
            )

            ax.set_xticks(positions)
            ax.set_xticklabels(
                [f"이미지 {i+1}" for i in positions]
            )

            ax.set_ylabel("Latency (ms)")
            ax.set_title("Model Inference Time Comparison")
            ax.legend()
            ax.grid(axis="y", alpha=0.3)

            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            # GPU 메모리 비교
            st.divider()

            st.header("💾 GPU 메모리 사용량 비교")

            fig, ax = plt.subplots(figsize=(11, 5))

            ax.bar(
                [p - width / 2 for p in positions],
                df["MUSIQ 메모리(MB)"],
                width,
                label="MUSIQ"
            )

            ax.bar(
                [p + width / 2 for p in positions],
                df["TOPIQ 메모리(MB)"],
                width,
                label="TOPIQ-NR"
            )

            ax.set_xticks(positions)
            ax.set_xticklabels(
                [f"이미지 {i+1}" for i in positions]
            )

            ax.set_ylabel("Additional GPU Memory (MB)")
            ax.set_title("GPU Memory Comparison")
            ax.legend()
            ax.grid(axis="y", alpha=0.3)

            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            # 자동 성능 분석
            st.divider()

            st.header("🔍 자동 성능 분석")

            if musiq_avg_time < topiq_avg_time:

                faster = "MUSIQ"

            else:

                faster = "TOPIQ-NR"

            speed_ratio = (
                max(musiq_avg_time, topiq_avg_time)
                / max(min(musiq_avg_time, topiq_avg_time), 0.000001)
            )

            st.success(
                f"🚀 더 빠른 모델: {faster}"
            )

            st.write(
                f"두 모델의 평균 추론 시간 차이는 약 {speed_ratio:.2f}배입니다."
            )

            if musiq_avg_memory < topiq_avg_memory:

                st.write("💾 GPU 메모리 효율이 높은 모델: MUSIQ")

            else:

                st.write("💾 GPU 메모리 효율이 높은 모델: TOPIQ-NR")

            st.info(
                "MUSIQ와 TOPIQ-NR은 서로 다른 품질 점수 체계를 사용합니다. "
                "따라서 점수의 크기만으로 모델의 평가 정확도를 직접 비교할 수 없습니다."
            )

            st.warning(
                "현재 품질 등급 기준은 시연을 위한 임시 기준입니다. "
                "실제 등급의 신뢰성을 확보하려면 MOS 데이터와 비교하여 검증해야 합니다."
            )

            # CSV 다운로드
            st.divider()

            st.header("📥 평가 결과 다운로드")

            csv_data = df.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                "전체 평가 결과 CSV 다운로드",
                data=csv_data,
                file_name="batch_image_quality_results.csv",
                mime="text/csv",
                use_container_width=True
            )

        except Exception as e:

            st.error(
                f"평가 중 오류가 발생했습니다: {e}"
            )

else:

    st.info("먼저 평가할 이미지를 업로드해 주세요.")

st.divider()

st.caption(
    "AI Image Quality Analyzer | MUSIQ & TOPIQ-NR | IQA-PyTorch"
)
