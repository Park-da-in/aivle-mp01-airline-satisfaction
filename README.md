# 항공사 고객 만족도 예측 및 서비스 개선

KT AIVLE School 10기 | Mini Project 01

## Project Overview

항공사 고객 데이터를 분석하여 고객 만족도와 관련된 주요 요인을 파악하고, 머신러닝 및 딥러닝 기반 만족도 예측 모델을 구축한 프로젝트입니다.

## My Role

- 타임키퍼 및 검토 담당자
- 데이터 분석 및 모델링 결과 검토
- 팀원 간 코드 리뷰 및 프로젝트 진행 관리 참여

## Tech Stack

- Python
- Pandas / NumPy
- Scikit-learn
- TensorFlow / Keras
- Matplotlib / Seaborn

## Main Features

- 데이터 전처리 및 탐색적 데이터 분석
- 데이터 기반 가설 검토
- 고객 만족도 예측 모델 구축
- 전처리 파이프라인 구성
- 재학습, 추가 학습, Fine-tuning 성능 비교

## Results

| Metric | Base Model | Fine-tuning |
|---|---:|---:|
| Accuracy | 90.00% | 95.14% |
| Recall (중립·불만족) | 82.20% | 97.91% |

신규 평가 데이터 350개를 대상으로 수행한 팀 Notebook의 혼동행렬 기준 결과입니다. 개인 단독 성과가 아니며, 독립적인 일반화 성능 평가에는 한계가 있습니다.

## Limitations & Future Improvements

- 학습 및 평가 데이터의 전처리 기준 일관성 확보
- 독립적인 테스트 데이터를 활용한 모델 검증
- 교차검증 및 추가 평가 지표 활용

## Project Documentation

- Notion Portfolio: [프로젝트 상세 페이지 링크 추가]
- Source Code: notebooks/
- Analysis Results: images/

## Credits

KT AIVLE School 10기 AI 04-06반 15조 팀 프로젝트
