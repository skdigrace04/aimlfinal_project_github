# aimlfinal_project_github

운동 동작 분류 프로젝트

MediaPipe와 1D CNN을 활용한 4가지 운동 동작 분류 프로젝트입니다.

분류 대상: Cross Knee Up, High Knees, Lunge, Skater Jump

## 1. 개발 환경 및 설치

- Python 3.10
- 실행 환경: CPU

가상환경 활성화 후 프로젝트 폴더에서 다음 명령어 실행:

```bash
pip install -r requirements.txt
```

## 2. 모델 학습

최종 1D CNN 모델 학습:

```bash
python scripts/p3_train.py
```

학습된 모델은 `checkpoints/final_cnn.pth`에 저장됩니다.

## 3. 데모 실행

데모 영상 생성:

```bash
python scripts/p6_demo_video.py
```

## 4. 실험 결과 요약

### 모델 성능 비교

| 항목 | Baseline MLP | 최종 1D CNN |
|---|---:|---:|
| 파라미터 수 | 388,804 | 32,388 |
| 교차검증 평균 정확도 | 75.9% | 88.2% |

### 클래스별 테스트 정확도

| 클래스 | 정확도 |
|---|---:|
| Cross Knee Up | 10.5% |
| High Knees | 33.3% |
| Lunge | 95.5% |
| Skater Jump | 94.7% |
| **전체 정확도** | **74.6%** |

최종 1D CNN은 Baseline MLP보다 교차검증 정확도가 향상되었으며, 파라미터 수는 약 91.7% 감소했습니다.

Lunge와 Skater Jump는 높은 테스트 정확도를 보였으나, Cross Knee Up과 High Knees는 서로 혼동하는 경우가 많았습니다.
