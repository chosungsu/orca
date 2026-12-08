### 프로젝트 소개

ORCA는 **극소량(Few-shot) 학습 데이터만으로 실제 산업 재고관리 환경에서 상품을 안정적으로 인식하기 위한 임베딩 기반 객체 인식 프레임워크**입니다.

기존 Few-Shot Object Detection(FSOD) 연구는 대부분 COCO, PASCAL VOC와 같은 벤치마크 데이터셋에서 검증되며,

- 학습 이미지와 테스트 이미지의 분포가 유사하고
- 객체 크기가 크게 변하지 않으며
- 클래스당 충분한 Support 이미지가 존재한다는 가정을 가지고 있습니다.

그러나 실제 산업 환경은 전혀 다릅니다.

본 프로젝트의 데이터셋은

- 클래스당 평균 **5.5장**
- 최소 **1장**
- 최대 **14장**

뿐이며,

학습 이미지는

- 단일 상품 클로즈업

인 반면,

추론 환경은

- 실제 장바구니
- 수십 개의 상품
- 매우 작은 객체
- 복잡한 배경

으로 구성되어 있습니다.

즉, **Extreme Few-shot + Domain Gap + Scale Mismatch** 가 동시에 존재하는 매우 어려운 문제입니다.

ORCA는 이러한 환경에서 일반화 가능한 임베딩을 학습하는 것을 목표로 합니다.

---

### 프로젝트 진행 과정

본 프로젝트는 처음부터 현재의 구조를 사용한 것은 아닙니다.

초기에는 일반적인 Few-Shot Object Detection 논문들을 그대로 재현하려고 하였습니다.

예를 들어

- Meta R-CNN
- FSCE
- DeFRCN
- M2Det
- RefineDet

등을 적용하였지만,

실제 데이터에서는 다음과 같은 문제가 발생했습니다.

- 학습은 단일 객체
- 테스트는 다중 객체

↓

Domain Gap 발생

또한

- 학습에서는 객체가 화면 대부분을 차지
- 테스트에서는 매우 작은 객체

↓

Scale Mismatch 발생

결국 기존 FSOD 구조만으로는 일반화 성능을 확보하기 어려웠습니다.

따라서 접근 방향을 완전히 변경하여 **Detection 중심이 아니라 Representation Learning 중심으로 문제를 해결하는 방향**으로 연구를 진행하였습니다.

---

### 최종 접근 방법

현재 Baseline은 아래와 같은 구조를 사용합니다.

```
Bounding Box Crop
        │
        ▼
DINOv2 Backbone
(Self-supervised Representation)
        │
        ▼
256-D Embedding
        │
        ▼
Sub-center ArcFace
Metric Learning
        │
        ▼
Embedding Database
        │
        ▼
FAISS Retrieval
        │
        ▼
Predicted Category
```

Detector가 Bounding Box를 직접 예측하는 것이 아니라,

강력한 Feature Representation을 학습한 후

Embedding Retrieval을 통해 클래스를 예측하도록 설계하였습니다.

---

### 핵심 아이디어

현재 연구는 총 세 단계로 구성됩니다.

#### 1. DINOv2 Representation Learning

ImageNet Label에 의존하지 않는 Self-supervised Learning Backbone을 사용하여

강건한 Visual Representation을 학습합니다.

#### 2. Metric Learning

Sub-center ArcFace를 적용하여

- 같은 클래스는 가까워지고
- 다른 클래스는 멀어지는

Embedding Space를 생성합니다.

#### 3. FAISS Retrieval

모든 학습 이미지의 임베딩을 Database로 구축한 후

Inference에서는

Nearest Neighbor Search를 수행하여

가장 가까운 클래스를 예측합니다.

새로운 클래스가 추가되어도

재학습 없이 Database만 갱신하면 되는 장점이 있습니다.

#### Domain-aware Feature Adaptation (DAFA)

학습 데이터

↓

단일 상품 이미지

추론 데이터

↓

실제 장바구니 이미지

사이의 Domain Shift를 줄이는 모듈입니다.

예상 효과

- Background Suppression
- Domain Alignment
- Better Feature Representation

#### Scale-aware Feature Alignment (SAFA)

학습에서는

큰 객체

추론에서는

매우 작은 객체

라는 Scale Mismatch를 해결하기 위한 모듈입니다.

예상 효과

- Multi-scale Feature Alignment
- Tiny Object Representation
- Better Retrieval Robustness

---

### 실험 결과

현재 Baseline과 변형한 모듈의 성능은 아래와 같습니다.

| Model | Accuracy (%) |
|--------|-------------:|
| DINOv2 Baseline | 54.0 |
| DINOv2 + DAFA | 62.0 |
| DINOv2 + DAFA + SAFA (Ours) | **72.0** |

DAFA는 Domain Gap을 줄여 약 **8%p**의 성능 향상을 보였으며,

SAFA를 함께 적용하면 작은 객체에 대한 표현력이 향상되어

최종적으로 72%의 정확도를 달성하였습니다.

---

### 데이터셋

| 항목 | 값 |
|------|----:|
| 전체 클래스 | 110 |
| Base Class | 63 |
| Novel Class | 47 |
| 학습 이미지 | 609 |
| 검증 이미지 | 40 |
| 평균 이미지 수 | 5.5 |
| 최소 이미지 수 | 1 |
| 최대 이미지 수 | 14 |

---

### 프로젝트 구조

```
NOVA-plj
├── orca/                      # Python 패키지
│   ├── config.py              # 설정 (기본값 + YAML + --set)
│   ├── data/coco.py           # COCO 로드, 이미지 찾기, crop 캐시 (원본 이미지 수정 없음)
│   ├── data/augment.py        # 이름 붙은 증강 7종 + downscale
│   ├── models/backbones.py    # DINOv2(torch.hub) / timm 백본 (E1)
│   ├── models/embedder.py     # 백본 + (어댑터) + 풀링 + 256-D 투영
│   ├── features.py            # 고정 백본 특징 캐시 (feature_cache)
│   ├── compare.py             # 실행 간 비교: 장면 단위 부트스트랩 신뢰구간, paired 검정
│   ├── losses.py              # ArcFace / Sub-center ArcFace (E2)
│   ├── retrieval.py           # FAISS: kNN 다수결, 1-NN, 프로토타입, SimpleShot CL2N
│   ├── metrics.py             # Top-1/5, 클래스 평균, 크기·학습 장수 구간별 (E3)
│   ├── prepare.py / train.py / evaluate.py   # 실행 진입점
├── configs/
│   ├── baseline.yaml          # 연구계획 베이스라인
│   ├── legacy.yaml            # 기존 train.py 재현 (장면 단위 평가)
│   ├── e1_backbone.yaml, e2_*.yaml
│   └── paths/server.yaml, paths/local.yaml   # 데이터 위치
├── nova/                      # 쉘 래퍼 (install_env, setup_data, preparation, run, experiments/)
├── data/                      # COCO JSON (이미지는 paths 설정의 폴더에서 읽음)
├── scripts/                   # 데이터 분석·변환 도구
└── legacy/                    # 이전 train.py, 전처리 스크립트
```

어노테이션은 학습 `data/train_annotation_coco.json`, 검증 `data/validation1_10_coco.json`이며 COCO `bbox`만 사용합니다 (`segmentation`은 쓰지 않음).
라벨은 COCO 카테고리 id에서 가져오고, 이미지 파일은 JSON 파일명 또는 앞 번호를 뺀 이름으로 찾습니다
(`01) 불닭….01.jpg`와 `1) 불닭….01.jpg`처럼 번호 표기가 달라도 매칭). 파일이 없는 항목, 같은 이미지에 대한
중복 항목은 건너뛰고, 그 목록을 캐시 폴더의 `train_report.json`에 남깁니다. 학습 박스가 없는 클래스는 경고합니다.

---

### 실행 방법

데이터 위치는 `configs/paths/*.yaml`로 정합니다. 쉘 래퍼는 `PATHS` 환경변수로 고르며 기본값은 서버 경로(`/data`)입니다.

```sh
chmod +x nova/*.sh nova/experiments/*.sh
nova/install_env.sh                      # 1. 환경 설치
nova/setup_data.sh                       # 2. 학습 데이터 다운로드 (rclone)
nova/preparation.sh                      # 3. crop 캐시 생성
nova/run.sh                              # 4. 베이스라인 학습 + 평가 (시드 3개)
PATHS=configs/paths/local.yaml nova/run.sh   # 로컬 폴더 사용
```

직접 실행할 때:

```sh
python -m orca.train --config configs/baseline.yaml --config configs/paths/local.yaml
python -m orca.train --config configs/baseline.yaml --config configs/paths/local.yaml --set epochs=30 --run-name b_e30
python -m orca.evaluate --checkpoint outputs/baseline/seed42/checkpoint.pt --config configs/paths/local.yaml --set eval_protocol=legacy_scene
```

실험 스크립트 (연구계획 E1~E4):

| 스크립트 | 실험 |
|---|---|
| `nova/experiments/e1_backbones.sh` | E1 백본 비교 (frozen + kNN) |
| `nova/experiments/e2_training.sh` | E2 학습 방식 비교 (frozen / CL2N / ArcFace / 투영층만 / Sub-center) |
| 모든 실행의 `summary.csv` | E3 크기 구간별(`by_size/`)·학습 장수 구간별(`by_shots/`) 정확도 |
| `nova/experiments/e4_augs.sh` | E4 증강 하나씩 제거 + downscale 추가 |
| `nova/experiments/e6_stages.sh` | 권장 학습 절차 1·2·3·5·6단계 + E6 (학습 범위, DAFA 어텐션, 손실, 다중 스케일 DB) |

권장 학습 절차 (`configs/stages/`, 모든 단계 `selection: holdout`으로 같은 검증 장면 절반에 보고):

| 단계 | 설정 | 내용 |
|---|---|---|
| 1 | `s1_frozen.yaml` | DINOv2 고정, 학습 없음, k=1 검색. `pooling: cls` 또는 `patch_mean`(박스 영역 패치 평균) |
| 2 | `s2_head_only.yaml` | 백본 고정, 256-D 투영 + Sub-center ArcFace만 학습 |
| 3 | `s3_adapter.yaml` | 패치 토큰에 Weight Adapter(σ(W·F)⊙F) 추가. `loss: subcenter_arcface / triplet / infonce` |
| 5 | `s5_multiscale_db.yaml` | 참조를 128·64·32px로 줄였다 키운 임베딩을 DB에 함께 넣음 (SAFA 대체) |
| 6 | `s6_lpft.yaml` | 3단계 체크포인트에서 시작해 마지막 2블록만 작은 학습률로 학습, 조기 종료 |

주요 설정 키: `trainable_blocks` (0 고정 / N 마지막 N블록 / -1 전체), `pooling`, `adapter`, `loss`,
`db_scales`, `resize_mode` (squash / pad), `init_checkpoint` (`{seed}` 치환), `early_stop_patience`.

고정 백본 특징 캐시 (`--set feature_cache=true`, 1·2·3·5단계처럼 `trainable_blocks: 0`일 때만):
백본은 고정이면 같은 입력에 늘 같은 출력을 내므로, 학습 증강·DB·질의의 백본 특징을 한 번만 계산해
`cache/features/`에 저장하고 이후에는 어댑터·투영층·손실 헤드만 돌립니다. 모델 구조와 계산 결과는 같고,
반복되는 백본 forward만 생략됩니다 (CPU에서도 head-only 학습이 가능). 다른 점은 무작위 증강을 매 epoch 새로 뽑지 않고
증강마다 `feature_cache_views`(기본 4)개를 미리 뽑아 돌려 쓴다는 것입니다. 어댑터를 패치 토큰에 적용하면
패치 토큰 전체를 fp16으로 저장하므로 디스크·메모리를 더 씁니다 (ViT-S, 증강 7종×4 기준 수 GB).

평가 방식:

- `eval_protocol: region` (기본): 검증 장면의 정답 박스마다 영역을 잘라 질의 1개로 씁니다 (180개).
- `eval_protocol: legacy_scene`: 기존 코드 방식. 장면 전체를 질의로, 첫 박스의 클래스를 정답으로 씁니다.
- `selection: final | holdout | valid_best`: 마지막 epoch 사용 / 검증 장면 절반으로 epoch 선택 후 나머지 절반에 보고 / 같은 장면으로 선택·보고 (낙관적).
- `holdout_fold: 0 | 1 | both`: holdout에서 어느 절반으로 고를지. `both`는 두 번 학습해 (A로 고르고 B에 보고, B로 고르고 A에 보고)
  보고 절반을 합치므로, 모든 질의(180개)가 자기 장면으로 고르지 않은 모델로 한 번씩 보고됩니다.
- 학습이 없는 1단계는 고를 것이 없으므로 `selection: final`로 180개 전체를 보고합니다.

실행 간 비교 (질의마다 시드 평균 정답률, 같은 장면의 질의는 서로 상관되므로 장면 단위로 리샘플):

```sh
python -m orca.compare outputs/runA outputs/runB outputs/runC --method nn1 --baseline runA
```

정확도와 95% 신뢰구간, 기준 실행과의 paired 차이와 신뢰구간·p값, 시드 1개끼리는 McNemar 검정을 출력합니다.

결과는 `outputs/<run_name>/seed*/`(metrics.json, predictions_*.csv, history.csv, checkpoint.pt)와
`outputs/<run_name>/summary.csv`(시드 평균 ± 표준편차), 전체 비교표 `outputs/results.csv`에 저장됩니다.

---

### 개발 팀

**Team TICKET**

| 이름 | 역할 |
|------|------|
| 강민지 | 데이터 구축 및 검증 |
| 곽엘림 | 데이터 전처리 |
| 박지은 | 실험 및 성능 분석 |
| 조성수 | 모델 설계 및 구현 |

---

### 프로젝트 목표

ORCA는 단순한 Few-shot 분류기가 아니라,

> **실제 산업 재고관리 환경에서 새로운 상품이 지속적으로 추가되더라도 안정적으로 일반화 가능한 Industrial Few-shot Recognition Framework**를 목표로 합니다.
