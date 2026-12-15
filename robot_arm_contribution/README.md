# 텀블러 이송 분류 프로젝트 개인 기여 자료

로봇팔의 텀블러 이송을 분석하면서 제가 제안한 가설과 실험 방향을 정리했습니다. 실험 코드 작성·실행과 결과 정리에는 AI를 활용했습니다. 이 묶음에는 실험 보고서, 집계 결과, 재현 스크립트 30개, 영상 판독에서 작성한 에피소드별 주석 3개가 들어 있습니다. 원본 관절 로그, 영상, 영상 프레임, 모델 가중치는 제외했습니다.

| 제가 제안하거나 검토한 내용 | 관련 자료 |
|---|---|
| 파지·이송·놓기 단계로 나누고, 팔과 손목의 앞뒤 움직임이 어떻게 연결되는지 가설 제시 | [가설과 대표 사례](앞팔_손목_상호작용_실험과_대표데이터.md), [가산·상호작용 모델 대조](팔_손목_속도_상호작용_검증.md) |
| 결정트리의 분기와 깊이를 바꿔 모델 선택 근거 확인 | [단순화 트리 검증](단순화_트리_가설_검증과_대표데이터.md) |
| 실제와 시뮬레이션에서 공통으로 나타나는 경향 탐색 | [구간별 특징 조합](파지_이송_놓기_공통가설_실험.md), [환경 간 전이 결과](shared_domain_rule_results.csv) |
| 영상과 관절 CSV를 맞춰 실패 구간을 확인하고, 영상 정보를 학습에만 활용하도록 제안 | [실패 구간 검증](영상_CSV_실패구간_검증.md), [CSV 전용 평가](영상_보조학습_CSV_전용_검증.md) |
| 분기점 근처의 사례에만 보조 점수를 적용하고 오경보까지 검토 | [조건부 결합](트리_애매한_판정_조건부_결합_실험.md), [추가 판정 조건](단순_트리_추가_판정_조건.md), [실패와 오경보 사례](놓기_판정_특징과_실패_오경보_사례.md) |

보고서에 나온 기존 테스트 19건은 여러 실험에서 재사용했습니다. 99개 재분할 또한 같은 91건을 서로 다르게 나눈 탐색적 비교입니다. 이 묶음은 실험 증빙 자료이며, 팀의 최종 실행 코드와 별도로 정리했습니다.

## 재현 준비

Python 3.12 환경에서 `robot_arm_contribution/`을 현재 폴더로 열고 실행합니다. `ROBOT_PROJECT_ROOT`는 아래 입력이 있는 **팀 프로젝트 폴더**를 가리킵니다. 이 폴더에 `robot_arm_contribution/`을 직접 넣은 경우 기본 위치가 팀 프로젝트 폴더입니다. 결과는 `experiments/`에 생성됩니다.

```powershell
python -m pip install -r experiments/requirements.txt
$env:ROBOT_PROJECT_ROOT = 'C:/path/to/team/project'
```

| 입력 위치 | 필요한 실험 |
|---|---|
| `results/preprocessing/features.csv`, `results/preprocessing/test_features.csv` | 분류 실험 전반. 이 프로젝트의 기존 개발 72건·테스트 19건 파일을 사용합니다. |
| `results/classification/classification_split_sensitivity.csv` | 기존 19건을 뺀 99개 재분할 비교 |
| `preprocess.py`, `data/real/csv/`, `data/sim/csv/` | 원본 관절 로그에서 특징을 다시 계산하는 실험. 각 CSV 폴더는 팀 프로젝트의 `success/`, `fail/` 구조를 그대로 사용합니다. |
| `results/classification/event_preprocessing_comparison.csv` | 과거 SVM 설정 재검증(`svm_recheck.py`) |
| `experiments/video_failure_notes.csv`, `video_success_windows.csv`, `video_posture_labels.csv` | 영상 판독 주석입니다. ZIP에 포함돼 있어 영상 보조 학습 재현에 사용할 수 있습니다. |

## 주요 실험 코드와 실행 순서

아래 표 순서대로 진행하면 선행 실험의 생성 파일을 다음 실험에서 읽을 수 있습니다. 표의 각 명령 앞에는 `python experiments/`를 붙입니다. 예를 들어 첫 명령은 `python experiments/interaction_check.py`입니다.

| 실험 | 코드와 실행 순서 | 주요 결과 |
|---|---|---|
| 앞 구간 팔 속도와 중간 손목 속도의 상호작용 | [`interaction_check.py`](experiments/interaction_check.py) | 가산·상호작용 로지스틱 회귀 비교와 효과 곡선 |
| 단순화 트리 및 분기 제거 | [`tree_node_check.py`](experiments/tree_node_check.py) | 최대 깊이·말단 표본 수·두 번째 분기의 대조 |
| 두 환경의 공통 방향 탐색 | [`shared_hypothesis_check.py`](experiments/shared_hypothesis_check.py) | 단일 특징 및 팔·손목 속도 대비 검증 |
| 파지·이송·놓기 특징 결합 | [`phase_hypothesis_check.py`](experiments/phase_hypothesis_check.py) | 구간별 조합 19개와 `phase_hypothesis_inputs_first_opening.csv` 생성 |
| 두 환경 간 전이 및 공통 기준 | [`shared_domain_rule.py`](experiments/shared_domain_rule.py) | 실제→시뮬레이션·시뮬레이션→실제 비교. 직전 단계의 입력 CSV 사용 |
| 영상 주석과 CSV의 놓기 시점 비교 | [`video_release_check.py`](experiments/video_release_check.py) | 놓기 시점 정렬, 특징별 AUC 및 `video_release_csv_features.csv` 생성 |
| 영상 라벨을 학습에만 사용하는 실험 | [`video_supervised_csv.py`](experiments/video_supervised_csv.py) | 영상의 이탈 시점·자세를 이용해 학습 후 CSV만 입력해 평가 |
| 트리가 애매한 경우 공통 점수 적용 | [`conditional_tree_blend.py`](experiments/conditional_tree_blend.py) | 분기 근접도·말단 확신도에 따른 보조 규칙 비교 |
| 놓기 특징과 추가 판정 조건 | [`tree_secondary_conditions.py`](experiments/tree_secondary_conditions.py) | 놓기 점수, 보조 모델 일치, 트리 투표의 효과 비교. `video_release_check.py`의 생성 파일 사용 |
| 실패 추가 검출·오경보 사례 설명 | [`tree_release_explanation.py`](experiments/tree_release_explanation.py) | 특징 기여도와 제외 실험. `video_release_check.py` 및 `tree_secondary_conditions.py`의 결과 사용 |

영상 프레임을 다시 뽑으려면 `ffmpeg`와 `ffprobe`가 PATH에 있어야 합니다. 영상 폴더가 팀 프로젝트의 `data/` 밖에 있으면 `ROBOT_VIDEO_ROOT`에 `real/video/` 및 `sim/video/{fail,success}/`가 있는 `data/` 경로를 지정합니다. 아래 명령은 `experiments/video_review_output/`에 검토용 시트를 만드는 데 쓰였습니다. 자세와 경계 주석은 이 시트를 보고 수동으로 기록했습니다.

```powershell
$env:ROBOT_VIDEO_ROOT = 'C:/path/to/video/data'
python experiments/video_phase_review.py --domain real --crop --width 174 --per-page 4
python experiments/video_phase_review.py --domain sim --uniform 18 --crop --width 174 --per-page 3
python experiments/video_posture_review.py
```

## 추가 모델 비교 스크립트

모든 명령은 `python experiments/`로 시작합니다. 같은 스크립트에 `development`와 `holdout`이 있으면 개발 실행에서 설정 JSON을 만든 뒤 기존 테스트를 실행합니다.

| 코드 | 실험 및 실행 인수 |
|---|---|
| [`benchmark.py`](experiments/benchmark.py) | 비트리 모델과 특징 대량 비교. `development` → `holdout` |
| [`controls.py`](experiments/controls.py) | 앞뒤 특징을 따로 쓰거나 함께 쓰는 대조. `development` → `holdout` → `resplit` |
| [`pair_ablation.py`](experiments/pair_ablation.py) | 두 특징의 모델·증강 비교. `development` → `holdout` |
| [`domain_robust.py`](experiments/domain_robust.py) | 환경 보정·가중 로지스틱 회귀. `development` → `holdout` |
| [`stress_test.py`](experiments/stress_test.py), [`ensemble.py`](experiments/ensemble.py) | 재분할, 환경 간 전이, 비트리 다수결. 위 `pair_ablation.py`와 `domain_robust.py`의 개발 실행 후, 인수 없이 실행 |
| [`permutation.py`](experiments/permutation.py) | 특징 선택 순열 검정. `--runs 999` |
| [`perturbation.py`](experiments/perturbation.py), [`plot_boundaries.py`](experiments/plot_boundaries.py), [`source_addition.py`](experiments/source_addition.py) | 입력 교란, 판정 경계 그림, 학습 환경 조합 비교. `pair_ablation.py development` 후 각각 인수 없이 실행 |
| [`cadence.py`](experiments/cadence.py) | 샘플링 주기 보정. `development` → `holdout` → `resplit` |
| [`tracking.py`](experiments/tracking.py) | 관절 명령값과 관측값의 차이. `development` → `holdout` |
| [`pooled_experts.py`](experiments/pooled_experts.py) | 환경별 모델 결합. `development` → `holdout` |
| [`smooth_context.py`](experiments/smooth_context.py) | 가우시안 프로세스와 완만한 상호작용. `development` → `holdout` |
| [`svm_recheck.py`](experiments/svm_recheck.py) | RBF SVM 규제·폭·입력 범위 재검증. 인수 없이 실행 |
| [`thresholds.py`](experiments/thresholds.py) | 실패 판정 임계값 비교. `development` → `holdout` |
| [`temporal_models.py`](experiments/temporal_models.py) | CNN·GRU·HMM은 `neural development` → `neural holdout` 순으로 실행하고 `torch`, `hmmlearn`을 추가 설치합니다. TabPFN은 `tabpfn development` → `tabpfn holdout` → `tabpfn resplit` 순으로 실행하고 매번 `--checkpoint <공식 v2 가중치 경로>`를 붙입니다. 별도의 `tabpfn`, `torch` 환경과 체크포인트가 필요합니다. |
| [`representations.py`](experiments/representations.py) | 경로 설정과 특징 구성 공통 모듈. 위 스크립트가 불러옵니다. |
