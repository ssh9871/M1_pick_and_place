# Alice M1 | 로봇의 텀블러 이송 평가

로봇이 텀블러를 집어 상자로 옮기는 한 번의 시도를 관절 로그로 평가한다. 깊이 2의 결정 트리가 성공·실패를 예측하고, Ward 군집이 텀블러를 놓기 직전 팔과 손목의 감속 유형을 구분한다. 두 결과를 합쳐 에피소드마다 점수 하나를 출력한다.

[최종 보고서](docs/problem_solving_process.md) · [과제 원문](docs/IC-PBL%20Project%20Description.pdf) · [평가 코드](evaluate_episodes.py) · [실행 결과](result.csv)

## 실행

Python 3.12에서 검증했다. 평가에는 Python 표준 라이브러리만 사용한다. 학습된 트리의 분기, 분위수 변환값, Ward 군집 중심과 배점이 평가 코드에 들어 있다.

1. `evaluate_episodes.py`가 있는 저장소 루트에서 터미널을 연다.
2. 같은 위치에 `test/` 폴더를 만들고 평가할 CSV를 넣은 뒤 아래 명령을 실행한다. `test/`와 학습 원본 `data/`는 Git 저장소에서 제외했다.
3. 실행이 끝나면 [result.csv](result.csv)의 마지막 열에서 오류 여부를 확인한다.

```powershell
python -B evaluate_episodes.py
```

**새 데이터만 평가할 때**는 빈 폴더에 [evaluate_episodes.py](evaluate_episodes.py)를 복사하고 그 옆에 `test/`를 만들어 평가할 CSV만 넣는다. 그 폴더에서 같은 명령을 실행한다. 평가기는 `test/`의 하위 폴더까지 읽고 실행 파일 옆의 `result.csv`를 덮어쓴다.

## 결과 읽기

입력 CSV 하나당 한 행을 기록한다. 다음은 제공된 예제의 첫 두 행이다.

| file_name | prediction | motion_type | episode_score | error |
|---|---|---|---:|---|
| episode_001.csv | success | more_braking | 95.50 | |
| episode_002.csv | fail | more_braking | 5.50 | |

`file_name`은 `test/` 기준 상대 경로다. 입력 처리에 실패한 행에는 `error`에 사유가 표시되고 예측과 점수는 비어 있다. 나머지 파일은 계속 평가한다.

### 점수 산정

**에피소드 점수 = 90 × 성공 예측값 + 10 × Ward 가중치**다. 성공 예측값은 `success`일 때 1, `fail`일 때 0이다.

| 놓기 직전 감속 | motion_type | 가중치 | 성공 예측 | 실패 예측 |
|---|---|---:|---:|---:|
| 큼 | `more_braking` | 0.55 | 95.50 | 5.50 |
| 작음 | `less_braking` | 0.45 | 94.50 | 4.50 |

같은 성공·실패 예측 안에서 감속 유형에 따라 1점 차이가 난다. 가중치는 감속 방식에 부여한 고정값이다. 관절 로그만으로 물체의 기울기나 미끄러짐을 직접 확인할 수 없으므로 점수를 실제 성공 확률로 해석할 수 없다.

## 입력 데이터 사전

과제에서 지정한 2차 형식을 사용한다. 한 파일은 한 에피소드이며 한 행은 한 프레임이다. UTF-8 CSV의 헤더는 아래 57개 열로 구성한다. 열 순서는 자유롭다.

| 구분 | 열 수 | 이름과 의미 |
|---|---:|---|
| 식별자 | 2 | `episode_index`, `task_index`는 파일 안에서 각각 하나의 값으로 고정 |
| 순서와 시간 | 3 | `frame_index`는 0부터 1씩 증가하고 `index`와 `timestamp`(초)는 각각 매 행 증가 |
| 관측값 | 26 | `observation.state.` 뒤에 양팔 14개와 양손 12개의 관절 이름을 붙인 실제 관측값 |
| 명령값 | 26 | `action.` 뒤에 같은 관절 이름을 붙인 목표값 |

- 팔은 좌우 접두사 `l_`, `r_`에 어깨 `sh_p`, `sh_r`, `sh_y`, 팔꿈치 `el_p`, 손목 `wr_p`, `wr_r`, `wr_y`를 붙인다.
- 손은 `left_`, `right_`에 `thumb`, `thumb_aux`, `index`, `middle`, `ring`, `pinky`를 붙인다.
- 최소 6프레임이 필요하다. 모든 값은 유한한 수여야 하며 식별자와 인덱스는 음이 아닌 정수여야 한다.

## 평가 과정

1. **작업 팔 선택** — 양팔 7관절의 프레임 간 절대 변화량을 누적해 더 많이 움직인 팔을 고른다. 출처와 정답은 입력할 필요가 없다.
2. **성공·실패 예측** — 실제 시간과 관절 이동량으로 상대 속도를 계산한다. 결정 트리는 활동 구간 초반의 팔·손목과 전체 기록 중반의 손목 움직임을 사용한다.
3. **놓기 유형 판정** — 엄지를 제외한 네 손가락이 가장 크게 열리는 시점을 기준으로 팔과 손목의 감속을 계산한다. 두 특징에 개발 자료의 공통 분위수 변환을 적용하고 가장 가까운 Ward 군집 중심에 배정한다.

세부 계산식과 예외 처리, 모델 비교 및 영상 검토 근거는 [최종 보고서](docs/problem_solving_process.md)에 정리했다.

## 검증 결과

원본 91건을 출처와 성공·실패 비율에 따라 개발 72건과 공통 테스트 19건으로 나눴다(시드 42). 아래 수치는 **공통 테스트의 성공·실패 분류 성능**이다.

| 출처 | 개발 | 공통 테스트 | 정답 수 | 정확도 | 균형 정확도 |
|---|---:|---:|---:|---:|---:|
| 현실 | 38 | 10 | 7 | 70.0% | 70.8% |
| 시뮬레이션 | 34 | 9 | 8 | 88.9% | 87.5% |
| **전체** | **72** | **19** | **15** | **78.9%** | **79.4%** |

제출용 결과표에는 개발 자료까지 포함한 91건이 있다. [파일명 대응표](results/batch_demo_inputs.csv)에서 `split`이 `common_test`인 19건을 골라 [분류 성능표](results/classification/classification_test_summary.csv)와 [Ward 배정 및 점수표](results/clustering/motion_search/video_review/ward_video_observations.csv)를 확인할 수 있다. 점수표의 최종 점수 열은 `example_episode_score`다.

## 실험 재현

평가 결과를 학습 자료에서 다시 확인하려면 별도로 준비한 원본 `data/`와 저장된 [results/](results/)가 필요하다. Python 3.12 가상환경에서 아래 명령을 순서대로 실행한다.

```powershell
python -m pip install numpy==2.5.4 pandas==3.1.0 scipy==1.18.1 scikit-learn==1.9.1 matplotlib==3.11.2 threadpoolctl==3.8.0 pillow==13.0.0 imageio-ffmpeg==0.8.1
python -B preprocess.py
python -B reproduce_results.py
```

[전처리 코드](preprocess.py)는 두 원본 형식을 읽어 개발·테스트 특징표를 갱신한다. [재현 코드](reproduce_results.py)는 결정 트리 예측, 분할 민감도, 파지 후보와 최종 놓기 Ward 군집의 배정 및 점수를 저장된 결과와 대조한다. `cluster.py`와 `test_clustering.py`는 4개 특징을 사용한 비교 실험용이다.
