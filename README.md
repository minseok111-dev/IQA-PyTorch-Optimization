# IQA-PyTorch 기반 MUSIQ 추론 성능 최적화

## 1. 프로젝트 소개

본 프로젝트는 IQA-PyTorch 라이브러리를 활용하여 이미지 품질을 평가하고, MUSIQ와 TOPIQ-NR 모델의 추론 성능을 비교하는 프로젝트입니다.

이미지 품질 평가 결과뿐만 아니라 추론 시간, GPU 메모리 사용량 등을 측정하여 모델별 성능을 분석합니다.

## 2. 주요 기능

- MUSIQ 모델을 이용한 이미지 품질 평가
- TOPIQ-NR 모델을 이용한 이미지 품질 평가
- FP32와 FP16 정밀도 비교
- Batch Size에 따른 추론 성능 측정
- 추론 시간 및 GPU 메모리 사용량 측정
- PLCC 및 SRCC를 이용한 품질 예측 성능 분석
- Streamlit 기반 이미지 품질 분석 웹 인터페이스
- 여러 이미지 일괄 평가 및 CSV 결과 저장

## 3. 개발 환경

- OS: Windows
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU
- Language: Python
- Deep Learning: PyTorch
- Library: IQA-PyTorch (pyiqa)
- Visualization: Streamlit, Pandas, Matplotlib

## 4. 사용 모델

### MUSIQ
이미지의 전반적인 품질을 평가하는 No-Reference Image Quality Assessment 모델입니다.

### TOPIQ-NR
참조 이미지 없이 입력 이미지의 품질을 평가하는 No-Reference Image Quality Assessment 모델입니다.

## 5. 실행 방법

필요한 라이브러리를 설치합니다.

```bash
pip install torch torchvision pyiqa streamlit pandas pillow matplotlib
```

프로젝트 폴더에서 웹 애플리케이션을 실행합니다.

```bash
streamlit run app.py
```

브라우저에서 이미지 업로드 후 품질 평가를 진행할 수 있습니다.

## 6. 성능 최적화 실험

FP32와 FP16 정밀도를 비교하고, 추론 속도와 메모리 사용량의 변화를 분석했습니다.

주요 실험 항목:
- 추론 처리량 (Throughput)
- 추론 지연 시간 (Latency)
- GPU 메모리 사용량
- PLCC
- SRCC

FP16은 FP32보다 추론 속도와 메모리 효율을 개선할 수 있음을 실험으로 확인했습니다.

## 7. 프로젝트 결과

MUSIQ FP16은 품질 예측 성능과 추론 효율 사이에서 균형적인 결과를 보였습니다.

TOPIQ-NR FP16은 상대적으로 높은 처리량과 낮은 지연 시간을 보여 속도 중심의 설정에 적합했습니다.

두 모델은 서로 다른 점수 체계를 사용하므로 품질 점수의 절대적인 크기를 직접 비교하지 않았습니다.

## 8. 실행 화면

Streamlit 웹 인터페이스를 통해 이미지를 업로드하고 모델별 품질 평가 결과, 추론 시간 및 GPU 메모리 사용량을 확인할 수 있습니다.

## 9. 결론

본 프로젝트에서는 MUSIQ와 TOPIQ-NR 모델의 이미지 품질 평가 및 추론 성능을 비교했습니다. 또한 FP32와 FP16 정밀도 비교를 통해 추론 최적화 가능성을 확인했습니다. 실험 결과를 바탕으로 품질 평가 성능과 처리 속도 사이의 균형을 고려한 모델 설정을 제안했습니다.