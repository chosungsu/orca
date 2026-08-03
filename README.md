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

최종적으로 **72%**의 정확도를 달성하였습니다.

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
orca
│
├── checkpoints
├── data
│   ├── train
│   ├── valid
│   ├── example1_annotation_coco_remapped_cropped.json
│   └── validation1_10_coco_remapped_ver2.json
│
└── nova
│   ├── install_env.sh
│   ├── setup_data.sh
│   ├── preparation.sh
└── └── run.sh
```

---

### 실행 방법

#### 1. 환경 설치

```sh
chmod +x nova/install_env.sh
nova/install_env.sh
```

#### 2. 학습 데이터 로드

```sh
chmod +x nova/setup_data.sh
nova/setup_data.sh
```

#### 3. 데이터 전처리

```sh
chmod +x nova/preparation.sh
nova/preparation.sh
```

전처리 과정에서는

- COCO Annotation 로드
- Bounding Box Crop
- Annotation 자동 수정
- Crop Coordinate 저장

이 자동으로 수행됩니다.

#### 4. 학습 실행

```sh
chmod +x nova/run.sh
nova/run.sh
```

학습이 완료되면

```
checkpoints/
```

폴더에

- Best Model
- Final Model
- Training History

가 저장됩니다.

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