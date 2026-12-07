# ✈️ 항공사 고객 만족도 예측 및 모델 성능 개선

**KT AIVLE School 10기 · Mini Project 01 · AI 04-06반 15조**

항공사 고객의 서비스 이용 데이터를 분석하고, 신규 데이터에 대한 고객 만족도 예측 성능을 개선한 팀 프로젝트입니다. 데이터 탐색 및 가설 검토부터 전처리 파이프라인 구축, 딥러닝 모델의 재학습·추가 학습·미세조정 비교까지 진행했습니다.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas) ![scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)

## 1. 핵심 성과 (Team Results)

| 평가 지표 | Base Model | Fine-tuning | 변화 |
|---|---:|---:|---:|
| Accuracy | 90.00% | **95.14%** | +5.14%p |
| Recall (중립·불만족 고객) | 82.20% | **97.91%** | +15.71%p |
| 중립·불만족 고객 미탐지 | 34건 | **4건** | 30건 감소 |
| 전체 오분류 | 35건 | **17건** | 18건 감소 |

> 신규 평가 데이터 350개에 대한 팀 최종 Notebook의 저장된 혼동행렬에서 재계산한 결과입니다. 개인 단독 성과가 아니며, 독립적인 테스트 성능으로 해석하지 않습니다.

## 2. 프로젝트 개요 (Storyline)

### 문제 정의

- 고객 만족도와 관련된 주요 요인을 파악하고 초기 가설을 데이터로 검토합니다.
- 기존 예측 모델의 신규 데이터 성능을 확인합니다.
- 반복적인 전처리를 함수화하고, 추가 학습 방법에 따른 성능 차이를 비교합니다.
- 전체 정확도뿐 아니라 서비스 개선 대상인 중립·불만족 고객을 얼마나 잘 식별하는지도 고려합니다.

### 나의 역할 (My Role)

**박다인 | 타임키퍼 · 검토 담당자**

- 팀 프로젝트의 진행 일정 관리 지원
- 팀원들과 코드 리뷰 및 분석 결과 검토에 참여
- 데이터 분석을 통한 인사이트 도출 과정과 최종 산출물 완성에 참여

팀원 5명이 공동으로 수행한 프로젝트입니다. 아래 전처리 함수와 모델 학습 결과는 팀 산출물로 소개하며, 개인 단독 개발 범위나 기여율을 임의로 산정하지 않았습니다.

### 수행 과정

```mermaid
flowchart LR
    A[데이터 탐색 및 전처리] --> B[가설 수립 및 검토]
    B --> C[ML / DL 모델링]
    C --> D[전처리 파이프라인]
    D --> E[추가 학습 및 성능 비교]
```

## 3. 데이터 및 기술적 선택 (Problem Fit)

### 3.1 데이터 분석

초기에는 출발·도착 지연 시간이 만족도와 높은 관련성을 보일 것으로 예상했습니다. 그러나 팀 발표자료에 따르면 분석에서 뚜렷한 연관성이 나타나지 않았습니다. 팀은 지연 시간의 다수 이상치를 가능한 원인으로 해석했습니다. 이상치의 영향은 별도의 비교 실험이 필요합니다.

![출발 및 도착 지연 시간 분포](images/delay_distribution.png)

*출처: 팀 최종 발표 PPT 3페이지의 원본 boxplot. 지연 시간 분포와 이상치를 보여주며, 그 자체로 만족도와의 관계를 입증하지는 않습니다.*

### 3.2 전처리 파이프라인

신규 학습·평가 데이터마다 전처리 코드를 반복하는 문제를 줄이기 위해 `build_model_input(data, fit)` 함수를 구성했습니다.

| 단계 | 적용 방법 |
|---|---|
| 결측치 처리 | 수치형 중앙값, 범주형 최빈값 |
| Target 변환 | Satisfied = 1, Neutral or Dissatisfied = 0 |
| 변수 제거 | `ID`, `Unnamed: 0` |
| 범주형 처리 | Label Encoding |
| 설문 점수 처리 | 0~5점 범주 고정 후 One-hot Encoding |
| 데이터 분리 및 스케일링 | X/y 분리, MinMaxScaler |

```mermaid
flowchart LR
    A[CSV] --> B[결측치 처리 / Target 변환]
    B --> C[변수 제거 / 인코딩]
    C --> D[가변수화 / X-y 분리]
    D --> E[MinMaxScaler]
    E --> F[92개 입력 특성]
```

### 3.3 모델 및 학습 방식

기본 딥러닝 모델은 92개의 입력 특성을 받아 6개 은닉층을 거쳐 만족 확률을 출력합니다. 은닉층은 ReLU, 출력층은 Sigmoid를 사용하며, 이진 분류 손실은 Binary Crossentropy입니다. 기본 구조에는 Dropout이 포함되며 재학습·추가 학습 실험에는 Early Stopping을 사용했습니다.

| 방법 | 구현 방식 | 비교 목적 |
|---|---|---|
| Base Model | 기존 `base_model.keras` 평가 | 신규 데이터 기준선 확인 |
| Retraining | 동일 구조를 새로 초기화하여 학습 | 신규 데이터만으로 학습한 성능 확인 |
| Continued training | 기존 모델의 가중치로 추가 학습 | 기존 학습 정보 활용 |
| Fine-tuning | 기존 출력층 제거, 앞쪽 레이어 동결, Dense(8) 및 Sigmoid 출력층 추가 | 기존 특성 유지 및 신규 데이터 적응 |

Fine-tuning 모델의 총 파라미터는 67,735개이며, 학습 가능 파라미터는 2,775개입니다. 신규 학습 데이터 850개를 사용하고, 해당 방법은 50 epochs 및 validation_split=0.2로 학습했습니다.

## 4. 실험 결과 (Artifacts)

### 4.1 평가 조건

| 항목 | 내용 |
|---|---|
| 신규 학습 데이터 | 850개 |
| 신규 평가 데이터 | 350개 (중립·불만족 191개, 만족 159개) |
| 전처리 후 입력 특성 | 92개 |
| 분류 임계값 | 0.5 |
| 평가 지표 | Accuracy, 클래스별 Recall, Confusion Matrix |

### 4.2 모델별 성능 비교

| 모델 | Accuracy | Recall (중립·불만족) |
|---|---:|---:|
| Base Model | 90.00% | 82.20% |
| Retraining | 91.14% | 92.15% |
| Continued training | 92.00% | 87.96% |
| **Fine-tuning** | **95.14%** | **97.91%** |

![모델별 정확도와 Recall 비교](images/model_comparison.png)

*팀 Notebook의 저장된 혼동행렬에서 재계산한 결과. 두 평가 지표 모두 가장 높은 Fine-tuning을 최종 모델로 선정했습니다.*

### 4.3 오분류 분석

![기본 모델과 미세조정 모델 혼동행렬](images/confusion_matrices.png)

중립·불만족 고객을 만족 고객으로 잘못 예측한 사례가 34건에서 4건으로 감소했습니다. 반면 만족 고객을 중립·불만족으로 분류한 사례는 1건에서 13건으로 증가했습니다. 따라서 모델의 활용 목적에 따라 Recall뿐 아니라 Precision 및 분류 임계값을 함께 검토할 필요가 있습니다.

### 4.4 Fine-tuning 학습곡선

![Fine-tuning 학습곡선](images/fine_tuning_learning_curve.png)

*최종 Notebook의 실제 저장 출력. Train Loss와 Validation Loss가 함께 감소하는 흐름을 확인할 수 있습니다. 이 곡선만으로 독립 데이터에 대한 일반화 성능을 보장하지는 않습니다.*

## 5. 회고 및 개선 방향 (Reflection)

| 문제 / 한계 | 대응 및 향후 개선 |
|---|---|
| 초기 가설과 실제 분석 결과의 차이 | 이상치 처리 전후의 분석 결과를 비교하여 가설을 재검토 |
| 반복적인 전처리 | 전처리를 함수화했으나 결측치 대체 및 인코딩 기준을 학습 데이터에 고정하도록 개선 필요 |
| 스케일링 일관성 | 원본 코드는 기존 스케일러로 평가 데이터를 먼저 변환한 뒤 신규 학습 데이터에 다시 fit함. 동일한 학습 기준의 변환을 적용하도록 개선 필요 |
| 평가 데이터의 독립성 | 재학습 실험에서 평가 데이터가 Early Stopping의 validation에도 사용됨. 학습·검증·테스트를 분리하고 독립 테스트 및 교차검증 필요 |
| 불만족 고객 탐지와 만족 고객 오분류의 상충 | Precision, Recall, F1-score 및 임계값별 성능 추가 비교 |

**기록 간 수치 차이:** 발표 PPT 7페이지의 최종 정확도 94.9%, 중립·불만족 Recall 98.4%와 최종 Notebook의 저장된 결과(95.14%, 97.91%)가 다릅니다. 이 README의 표와 재구성 그래프는 Notebook 혼동행렬을 기준으로 통일했습니다. 원인을 확인하지 못했으며 재실행으로 검증한 수치는 아닙니다.

## 6. 실행 환경 및 코드 안내

- Python / Jupyter Notebook 또는 Google Colab
- 주요 라이브러리: Pandas, NumPy, scikit-learn, TensorFlow/Keras, Matplotlib, Seaborn, joblib

```bash
pip install pandas numpy scikit-learn tensorflow matplotlib seaborn joblib jupyter
```

최종 Notebook은 이전 학습 단계에서 생성된 모델과 데이터에 의존합니다. 다음 파일을 별도로 준비해야 합니다.

| 필요한 파일 | 용도 |
|---|---|
| `base_model.keras` | 기존 학습 모델 |
| `scaler.pkl` | 기존 스케일러 |
| `new_train.csv` | 신규 학습 데이터 |
| `new_test.csv` | 신규 평가 데이터 |

Colab에서는 Notebook의 `path`를 자신의 Drive 폴더에 맞게 수정합니다. 로컬에서는 Notebook의 작업 디렉터리에 필요한 파일을 준비합니다. 정확한 패키지 버전 및 전체 실행 재현성은 확인되지 않았습니다. 신뢰할 수 있는 스케일러 파일만 불러오고, 원본 데이터·모델은 공개 허용 여부를 확인한 후 사용합니다.

## 7. 저장소 구성

권장 업로드 구조 (Notebook은 보유한 원본을 공개 허용 여부 확인 후 추가):

```text
aivle-mp01-airline-satisfaction/
├── README.md
├── notebooks/
│   └── 03_team_model_training.ipynb
└── images/
    ├── delay_distribution.png
    ├── model_comparison.png
    ├── confusion_matrices.png
    └── fine_tuning_learning_curve.png
```

## 8. 기술 키워드 (Keywords)

`Python` · `EDA` · `Data Preprocessing` · `Binary Classification` · `TensorFlow` · `Keras` · `Fine-tuning` · `Model Evaluation` · `Error Analysis` · `Code Review`

## Credits

KT AIVLE School 10기 AI 04-06반 15조 팀 프로젝트. 성능 수치와 모델 구현은 팀 공동 산출물에 근거하며, 그래프는 최종 발표자료 및 Notebook에서 추출하거나 저장된 평가 결과를 바탕으로 재구성했습니다.
