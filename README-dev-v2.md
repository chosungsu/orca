# Development Plan v2: Retail Few-Shot & Zero-Shot Small Object Detection (R-FSSOD)

본 문서는 리테일 쇼핑카트 도메인에서의 **One-shot 탐지**, **Zero-shot 일반화**, **도메인 격차 해소**를 위한 연구 태스크와 구현 전략을 정의합니다.

---

## 1. 프로젝트 개요

| 항목 | 내용 |
|------|------|
| 도메인 | 리테일 쇼핑카트 자동 계산 |
| 데이터셋 | 110개 한국 제품, COCO JSON 포맷 |
| 학습 이미지 | 609장 (클래스당 1장, 흰색 배경 클로즈업) |
| 검증 이미지 | 40장 (카트 안 밀집 scene) |
| Base/Novel Split | 63 base + 47 novel |
| 핵심 태스크 | One-shot 탐지 + Zero-shot 일반화 + 도메인 격차 해소 |
| 목표 | 학술 논문 + 실용적 프로토타입 |

### 데이터 구조적 특성

- **학습 데이터**: 클래스당 1장, 흰색/단색 배경 클로즈업. 제품만 깔끔하게 노출된 참조샷.
- **테스트 데이터**: 카트 안에서 여러 제품이 밀집된 실전 scene.
- **핵심 도전**: 학습과 테스트 간 배경, 스케일, 밀집도가 완전히 다르며, 클래스당 데이터가 1장뿐.

---

## 2. Research Task 1: One-shot Object Detection

### 핵심 질문
> "제품 참조 이미지 1장으로 카트 안의 해당 제품을 찾아낼 수 있는가?"

### 모델 후보 비교

| 모델 | 방식 | One-shot 적합성 | Small Object | 프로젝트 내 위치 |
|------|------|-----------------|--------------|-----------------|
| **MetaR-CNN** | Meta-learning + ROI Attention | 높음 (1-shot 특화) | 중간 | `nova/MetaR-CNN/` |
| **Fewshot_Detection** | Feature Reweighting (ICCV 2019) | 높음 (1~5-shot) | 낮음 | `nova/Fewshot_Detection/` |
| **FewShotDetection** | FSCE-like Contrastive Proposal | 높음 (1-shot) | 중간 | `nova/FewShotDetection/` |
| **DeFRCN** | Decoupled FPN + Fine-tuning | 중간 (multi-shot 선호) | 높음 | `nova/DeFRCN/` |

### 추천 전략

- **1-shot 시나리오**: MetaR-CNN 또는 Fewshot_Detection 우선 시도
- **5-shot 이상 확장 시**: DeFRCN으로 전환 고려
- **공통 고려사항**:
  - ROI 특징의 클래스 불균형 (배경:전경 비율)
  - Support query 간 어텐션 메커니즘 설계
  - 소형 객체 특징 보존을 위한 고해상도 feature map 활용

---

## 3. Research Task 2: Zero-shot Generalization (Base → Novel)

### 핵심 질문
> "63개 base 클래스로만 학습한 모델이, novel 47개 클래스를 파인튜닝 없이 탐지할 수 있는가?"

### 정의

- **Zero-shot = Base classes만 학습 후, novel classes를 파인튜닝 없이 탐지하는 것**
- Meta-learning 관점: base classes에서 학습된 일반화 능력이 novel classes까지 확장되는지 확인

### 모델 후보 비교

| 모델 | Zero-shot 방식 | 적합성 | 비고 |
|------|---------------|--------|------|
| **MetaR-CNN** | Meta-training generalization | 중간 | Base→Novel 전이에 의존 |
| **CLIP + ViTDet** | 텍스트-이미지 대조 학습 | 높음 | 제품명 텍스트 활용 가능 |
| **Fewshot_Detection** | Feature Reweighting | 중간 | 1-shot은 필요하나 zero-shot 불가 |
| **os2d** | One-shot Detection | 낮음 | 1-shot 이상 필요 |

### 추천 전략

1. **CLIP 기반 zero-shot 베이스라인 구축**: 한국어 제품명 → CLIP 텍스트 인코더 → 유사도 기반 탐지
2. **MetaR-CNN meta-training과 결합**: Base classes에서 meta-learning 수행 후 novel classes generalization 측정
3. **Key Metric**: Base class mAP vs Novel class mAP 격차 측정

### 주요 고려사항

- 한국어 제품명의 의미적 모호성 (예: "코카콜라" vs "코카콜라제로")
- 텍스트 메타데이터 품질 (제품명 정규화 필요)
- Feature space 분석: base/novel 클래스 간 특징 분포 비교

---

## 4. Research Task 3: Domain Gap 해소

### 핵심 질문
> "흰색 배경 클로즈업으로 학습한 모델이, 카트 안 밀집 scene에서 동작하는가?"

### 도메인 격차의 3가지 차원

| 차원 | 학습 (Source) | 테스트 (Target) | 격차 크기 |
|------|--------------|-----------------|----------|
| **배경** | 흰색/단색 | 카트 내부, 다른 제품들 | 매우 큼 |
| **스케일** | 제품이 이미지의 대부분 | 카트 안에서 매우 작음 | 큼 |
| **밀집도** | 1객체/이미지 | 5~20객체/이미지 | 큼 |

### 해결 전략 비교

| 전략 | 방식 | 난이도 | 기대 효과 | 참고 모델 |
|------|------|--------|----------|----------|
| **Data Augmentation** | SAM 마스크 추출 → 빈 카트 배경에 Copy-Paste 합성 | 중간 | 높음 | MMDetection |
| **Domain Adaptation** | DANN, MMD 등 도메인 적응 기법 | 높음 | 중간 | Cross-Scale-DANN |
| **Multi-scale Training** | FPN + 다양한 입력 스케일 학습 | 낮음 | 중간 | DeFRCN |
| **Synthetic Data** | 단일 제품 클로즈업 → 밀집 scene 합성 | 중간 | 높음 | SAM + Copy-Paste |

### 추천 전략

1. **Phase 1 (즉시 적용)**: Multi-scale training + Data augmentation (_flip, rotation, color jitter)
2. **Phase 2 (핵심)**: SAM 기반 Copy-Paste 파이프라인 구축
   - 학습 이미지에서 SAM으로 정밀 마스크 추출
   - 빈 카트 배경 이미지 확보
   - 마스크를 빈 카트 위에 무작위 크기 축소, 회전, 밀집 배치하여 합성
3. **Phase 3 (선택)**: Domain Adaptation (DANN 등) 적용

---

## 5. 프로젝트 내 모델 종합 비교

### 가용 모델 목록

| 모델 | 기반 | 핵심 기법 | One-shot | Zero-shot | Small Object | CPU 학습 | 구현 난이도 |
|------|------|----------|----------|-----------|--------------|---------|------------|
| **MetaR-CNN** | Faster R-CNN (PyTorch 0.3.1) | Meta-learning + ROI Attention | ★★★ | ★☆☆ | ★★☆ | 가능 (Docker) | 중간 |
| **Fewshot_Detection** | Darknet (PyTorch) | Feature Reweighting | ★★★ | ★☆☆ | ★☆☆ | 가능 | 높음 (Py2→Py3) |
| **FewShotDetection** | Faster R-CNN (PyTorch) | Contrastive Proposal | ★★★ | ★☆☆ | ★★☆ | 가능 | 중간 |
| **DeFRCN** | Detectron2 | Decoupled FPN | ★★☆ | ★☆☆ | ★★★ | 어려움 (GPU) | 중간 |
| **os2d** | SSD-based | One-shot Detection | ★★☆ | ★☆☆ | ★★☆ | 가능 | 높음 |

### 추천 파이프라인

```
Phase 1: Fewshot_Detection (베이스라인 수립)
    ↓ Python 2→3 마이그레이션 필요
    ↓ base training → 1-shot/5-shot 벤치마크
    
Phase 2: MetaR-CNN (one-shot 성능 비교)
    ↓ Docker 환경 (CPU)
    ↓ 1-shot novel class 탐지 결과
    
Phase 3: Zero-shot 벤치마크 (CLIP + MetaR-CNN 결합)
    ↓ CLIP 기반 zero-shot baseline
    ↓ Base→Novel generalization 측정
    
Phase 4: Domain Gap 공격
    ↓ Copy-Paste 합성 데이터
    ↓ Multi-scale augmentation
    
Phase 5: 통합 평가 및 논문
    ↓ 최종 mAP 비교표
    ↓ 논문 초안
```

---

## 6. Implementation Roadmap

### Phase 0: 데이터 전처리 및 환경 구축 (1주)

| 작업 | 상세 | 산출물 |
|------|------|--------|
| Docker 환경 구축 | MetaR-CNN, Fewshot_Detection용 Dockerfile | Docker 이미지 2종 |
| 데이터 포맷 변환 | COCO JSON → YOLO .txt, Pascal VOC XML | 변환 스크립트 |
| 클래스 split 검증 | 63 base + 47 novel 확인 | `class_split.json` |
| 참조 이미지 준비 | 클래스별 1장 추출 | `support_images/` |

### Phase 1: Baseline 구축 — Fewshot_Detection (2주)

| 작업 | 상세 | 산출물 |
|------|------|--------|
| Python 2→3 마이그레이션 | `print`, `xrange`, dict 등 수정 | 호환 코드 |
| Base Training | 63개 base 클래스 학습 | `base_weights.pth` |
| 1-shot Fine-tuning | 47개 novel 클래스 각각 1-shot | 47개 모델 |
| 5-shot Fine-tuning | 47개 novel 클래스 각각 5-shot | 47개 모델 |
| 평가 | mAP@0.5 (base, novel, 전체) | 벤치마크 결과표 |

### Phase 2: MetaR-CNN One-shot 실험 (2주)

| 작업 | 상세 | 산출물 |
|------|------|--------|
| Docker 환경 준비 | `metarcnn-cpu` 이미지 빌드 완료 | Docker 이미지 |
| 데이터 준비 | Pascal VOC 포맷으로 변환 | VOCdevkit 구조 |
| Meta-training | Base classes로 meta-learning | `meta_weights.pth` |
| 1-shot 평가 | Novel classes 1-shot 탐지 | mAP 결과 |
| Fewshot_Detection과 비교 | 동일 조건 성능 비교 | 비교 분석표 |

### Phase 3: Zero-shot 벤치마크 (2주)

| 작업 | 상세 | 산출물 |
|------|------|--------|
| CLIP 베이스라인 | CLIP ViT-B/32 + 텍스트 프롬프트 | zero-shot 결과 |
| 한국어 제품명 처리 | 텍스트 프롬프트 엔지니어링 | 프롬프트 템플릿 |
| MetaR-CNN zero-shot | Base→Novel generalization 측정 | generalization gap |
| Feature 분석 | t-SNE / UMAP 시각화 | feature 분포 비교 |

### Phase 4: Domain Gap 공격 (2주)

| 작업 | 상세 | 산출물 |
|------|------|--------|
| SAM 마스크 추출 | 학습 이미지에서 정밀 마스크 | `masks/` |
| Copy-Paste 합성 | 빈 카트 배경 + 무작위 배치 | 합성 이미지 1k장 |
| Multi-scale 학습 | 다양한 입력 스케일 실험 | 스케일별 결과 |
| 도메인 적응 실험 | DANN 등 적용 (선택) | 적응 결과 |

### Phase 5: 통합 평가 및 논문 (1주)

| 작업 | 상세 | 산출물 |
|------|------|--------|
| 최종 벤치마크 | 모든 모델/설정 통합 평가 | 종합 결과표 |
| Ablation Study | 각 컴포넌트 기여도 분석 | 기여도 표 |
| 논문 초안 | 결과 분석 및 초안 작성 | 논문 초안 |

---

## 7. Key Metrics 및 평가 기준

### 주요 지표

| 지표 | 설명 | 목표 |
|------|------|------|
| **mAP@0.5 (novel)** | Novel 클래스 평균 정밀도 | > 0.10 (zero-shot), > 0.25 (1-shot) |
| **mAP@0.5 (base)** | Base 클래스 평균 정밀도 | > 0.40 |
| **Generalization Gap** | Base mAP - Novel mAP | < 0.20 |
| **Domain Gap Score** | 클로즈업 mAP - 카트 scene mAP | < 0.15 |
| **Inference Speed** | FPS (CPU) | > 1 FPS |

### 실험 설계

- **Fold 기반 평가**: Novel classes를 k-fold로 나누어 교차 검증
- **Shot 수 실험**: 1-shot, 3-shot, 5-shot에서의 성능 변화 측정
- **도메인 실험**: 클로즈업만 / 카트 scene만 / 혼합에서의 성능 비교

---

## 8. 참고 문헌

| 모델 | 논문 | 핵심 기법 |
|------|------|----------|
| MetaR-CNN | Yan et al., ICCV 2019 | Meta-learning for instance-level few-shot detection |
| DeFRCN | Qi et al., ICCV 2022 | Decoupled FPN for few-shot detection |
| Fewshot_Detection | Kang et al., ICCV 2019 | Feature Reweighting for few-shot detection |
| FSCE | Wang et al., CVPR 2021 | Contrastive proposal encoding for few-shot detection |
| CLIP | Radford et al., ICML 2021 | Contrastive language-image pre-training |
| SAM | Kirillov et al., ICCV 2023 | Segment Anything Model |
| os2d | Figurnov et al., CVPR 2020 | One-shot detection with adaptive computation |

---

## 9. 리스크 및 대응

| 리스크 | 가능성 | 영향 | 대응 |
|--------|--------|------|------|
| Python 2→3 마이그레이션 비용 | 높음 | 높음 | 코드 자동 변환 도구 (`2to3`) 활용 |
| CPU 학습 시간 부족 | 높음 | 중간 | Cloud GPU 대여 (Google Colab, AWS) |
| 도메인 격차가 너무 큼 | 중간 | 높음 | Synthetic data 강화, Domain Adaptation |
| Zero-shot 성능 부족 | 높음 | 중간 | One-shot으로 전환, Few-shot 실험 확대 |
| 한글 클래스명 인코딩 문제 | 중간 | 낮음 | UTF-8 로케일 강제 설정 |
