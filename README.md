# IQA-PyTorch 기반 MUSIQ 추론 성능 최적화

## 1. 프로젝트 소개

본 프로젝트는 IQA-PyTorch 라이브러리를 활용하여 이미지 품질을 평가하고, MUSIQ와 TOPIQ-NR 모델의 추론 성능을 비교 및 최적화하는 프로젝트입니다.

이미지 품질 평가 결과뿐만 아니라 추론 시간, 처리량(Throughput), GPU 메모리 사용량 등을 측정하여 모델별 성능을 분석합니다.

또한 FP32와 FP16 정밀도에 따른 성능 차이를 실험하고, 품질 예측 정확도와 추론 효율 사이의 균형을 고려한 최적의 모델 설정을 제안합니다.

## 2. 주요 기능

- MUSIQ 모델을 이용한 이미지 품질 평가
- TOPIQ-NR 모델을 이용한 이미지 품질 평가
- FP32와 FP16 정밀도 비교
- Batch Size에 따른 추론 성능 측정
- 추론 시간(Latency) 및 처리량(Throughput) 측정
- GPU 메모리 사용량 측정
- PLCC 및 SRCC를 이용한 품질 예측 성능 분석
- 모델별 성능 비교 및 자동 추천
- Streamlit 기반 이미지 품질 분석 웹 인터페이스
- 여러 이미지 일괄 평가 및 CSV 결과 저장

## 3. 개발 환경

- OS: Windows
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU
- Language: Python
- Deep Learning Framework: PyTorch
- Image Quality Assessment: IQA-PyTorch (pyiqa)
- Visualization: Streamlit, Pandas, Matplotlib
- Image Processing: Pillow, Torchvision

## 4. 사용 모델

### 4.1 MUSIQ

MUSIQ(Multi-scale Image Quality Transformer)는 이미지의 전반적인 품질을 평가하는 No-Reference Image Quality Assessment 모델입니다.

다양한 이미지 크기와 해상도에서 이미지의 품질 정보를 분석하여 품질 점수를 산출합니다.

### 4.2 TOPIQ-NR

TOPIQ-NR은 참조 이미지 없이 입력 이미지 자체의 품질을 평가하는 No-Reference Image Quality Assessment 모델입니다.

이미지의 시각적 특징을 분석하여 품질 점수를 산출하며, MUSIQ와의 추론 속도 및 메모리 사용량 비교에 활용했습니다.

## 5. 실행 방법

### 5.1 가상환경 생성

```bash
conda create -n quality-ai python=3.10
conda activate quality-ai
```

### 5.2 라이브러리 설치

```bash
pip install -r requirements.txt
```

### 5.3 웹 애플리케이션 실행

```bash
streamlit run app.py
```

브라우저에서 웹 인터페이스에 접속한 후 이미지를 업로드하면 MUSIQ와 TOPIQ-NR을 이용한 이미지 품질 평가를 진행할 수 있습니다.

## 6. 성능 최적화 실험

본 프로젝트에서는 MUSIQ와 TOPIQ-NR 모델을 대상으로 FP32와 FP16 정밀도에 따른 추론 성능을 비교했습니다.

동일한 Batch Size 5 환경에서 추론 처리량, 지연 시간, GPU 메모리 사용량 및 품질 예측 상관관계를 측정했습니다.

### 6.1 추론 성능 비교

| 모델 | 정밀도 | Throughput (images/sec) | Latency (ms) |
|---|---|---:|---:|
| MUSIQ | FP32 | 70.336 | 14.217 |
| MUSIQ | FP16 | 85.506 | 11.695 |
| TOPIQ-NR | FP32 | 68.841 | 14.526 |
| TOPIQ-NR | FP16 | 115.931 | 8.626 |

실험 결과 FP16 적용 시 두 모델 모두 처리량이 증가하고 추론 시간이 감소했습니다.

- MUSIQ FP16: 처리량 약 21.6% 증가
- TOPIQ-NR FP16: 처리량 약 68.4% 증가

### 6.2 GPU 메모리 사용량 비교

| 모델 | FP32 (MB) | FP16 (MB) |
|---|---:|---:|
| MUSIQ | 571.553 | 631.709 |
| TOPIQ-NR | 691.890 | 484.015 |

GPU 메모리 측정 결과 TOPIQ-NR은 FP16 적용 시 메모리 사용량이 감소했습니다.

반면 MUSIQ는 FP16 적용 시 측정된 메모리 사용량이 증가했습니다. 따라서 FP16이 모든 모델에서 동일하게 메모리 효율을 개선하는 것은 아니라는 점을 확인했습니다.

### 6.3 품질 예측 성능 비교

이미지 품질 예측 결과와 실제 주관적 품질 평가 결과 사이의 상관관계를 확인하기 위해 PLCC와 SRCC를 측정했습니다.

| 모델 | 정밀도 | PLCC | SRCC |
|---|---|---:|---:|
| MUSIQ | FP32 | 0.681434 | 0.574953 |
| MUSIQ | FP16 | 0.681426 | 0.574932 |
| TOPIQ-NR | FP32 | 0.562739 | 0.445359 |
| TOPIQ-NR | FP16 | 0.562720 | 0.445356 |

FP16 적용 전후의 PLCC와 SRCC 값은 거의 동일하게 유지되었습니다.

이를 통해 FP16을 적용하더라도 품질 예측 상관관계가 크게 변하지 않으면서 추론 효율을 개선할 수 있음을 확인했습니다.

## 7. 프로젝트 결과 및 모델 추천

실험 결과를 바탕으로 모델별 추천 설정을 다음과 같이 정리했습니다.

### 7.1 균형형 설정

**MUSIQ FP16**

- PLCC: 0.681426
- SRCC: 0.574932
- Throughput: 85.506 images/sec
- Latency: 11.695 ms

품질 예측 상관관계와 추론 효율을 종합적으로 고려했을 때 균형적인 선택입니다.

### 7.2 속도 우선 설정

**TOPIQ-NR FP16**

- Throughput: 115.931 images/sec
- Latency: 8.626 ms
- GPU Memory: 484.015 MB

가장 높은 처리량과 가장 낮은 추론 지연 시간을 보여 빠른 이미지 품질 평가가 필요한 환경에 적합합니다.

단, MUSIQ와 TOPIQ-NR은 서로 다른 품질 점수 체계를 사용하므로 점수의 절대적인 크기를 직접 비교하여 어느 모델이 더 정확하다고 판단할 수 없습니다.

## 8. 웹 애플리케이션 실행 화면

Streamlit을 이용하여 이미지 품질 분석 웹 인터페이스를 구현했습니다.

주요 기능은 다음과 같습니다.

- 이미지 업로드 및 미리보기
- MUSIQ와 TOPIQ-NR 품질 평가
- 이미지별 품질 등급 판정
- 모델별 추론 시간 및 GPU 메모리 표시
- 여러 이미지 일괄 평가
- 이미지별 품질 점수 그래프
- 모델별 추론 속도 및 GPU 메모리 비교
- 전체 평가 결과 CSV 다운로드

## 9. 결론

본 프로젝트에서는 IQA-PyTorch 기반의 MUSIQ와 TOPIQ-NR 모델을 활용하여 이미지 품질 평가 및 추론 성능 최적화를 진행했습니다.

FP32와 FP16 정밀도 비교 실험을 통해 FP16 적용 시 추론 처리량이 증가하고 지연 시간이 감소하는 것을 확인했습니다. 또한 PLCC와 SRCC를 비교하여 FP16 적용 전후의 품질 예측 상관관계가 거의 동일하게 유지됨을 확인했습니다.

실험 결과를 바탕으로 품질 예측 성능과 추론 효율 사이의 균형을 고려한 MUSIQ FP16 설정과 빠른 처리 속도를 우선하는 TOPIQ-NR FP16 설정을 제안했습니다.

최종적으로 벤치마크 실험 코드와 Streamlit 기반 웹 애플리케이션을 구현하여 이미지 품질 평가부터 모델 성능 비교 및 결과 저장까지 수행할 수 있는 시스템을 완성했습니다.

## 8. 실행 화면

### 단일 이미지 평가
![Single Result](docs/images/streamlit_single_result.png)

### 여러 이미지 일괄 평가
![Batch Result](docs/images/streamlit_batch_results.png)

## 9. 실험 결과 그래프

![Benchmark Comparison](docs/images/benchmark_comparison.png)