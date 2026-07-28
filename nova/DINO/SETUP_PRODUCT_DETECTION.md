# Korean Product Detection with DINO - Setup Guide

## 데이터셋 준비 완료 ✅

### 데이터 구조
```
/mnt/d/Downloads/VISION-plj/NOVA-plj/data/
├── coco_format/                       # DINO 학습용 COCO 포맷
│   ├── train2017/                     # 609 cropped images (symlink)
│   ├── val2017/                       # 40 validation images (symlink)
│   └── annotations/
│       ├── instances_train2017.json   # 609 images, 609 annotations, 110 classes
│       └── instances_val2017.json     # 40 images, 180 annotations, 110 classes
│
├── train_cropped/                     # Cropped training images
│   └── *.jpg                          # 609 images (~2386x2356 avg)
│
└── valid/                             # Original validation images
    └── cart_*.jpg                     # 40 images (1080x1440)
```

### 데이터 특성
- **학습 데이터**: 609장, Cropped (BBox 중심 + 마진), 평균 크기 2386x2356
- **검증 데이터**: 40장, 원본 (카트 이미지), 고정 크기 1080x1440
- **클래스**: 110개 (한국 제품)
- **Few-Shot**: 클래스당 1~14개 샘플

---

## 환경 구축

### 1. 기본 Dependencies 설치

```bash
cd /mnt/d/Downloads/VISION-plj/NOVA-plj/nova/DINO

# Python 패키지 설치
pip install cython scipy termcolor addict yapf timm pycocotools

# PyTorch (CUDA 버전 필요)
# 예시: CUDA 11.1 기준
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 -f https://download.pytorch.org/whl/torch_stable.html
```

### 2. CUDA Operators 컴파일 (필수)

**CUDA 환경에서만 가능**

```bash
cd models/dino/ops
python setup.py build install

# 테스트
python test.py
# 모든 checking이 True여야 함
```

---

## 학습 실행

### 단일 GPU 학습

```bash
cd /mnt/d/Downloads/VISION-plj/NOVA-plj/nova/DINO

bash scripts/DINO_train_product.sh
```

### 멀티 GPU 학습 (권장)

```bash
# 4 GPU 예시
bash scripts/DINO_train_dist.sh /mnt/d/Downloads/VISION-plj/NOVA-plj/data/coco_format
```

---

## Config 설명

**파일**: `config/DINO/DINO_4scale_product.py`

주요 설정:
- `num_classes = 110`: 110개 제품 클래스
- `epochs = 50`: Few-shot 시나리오에 맞게 증가
- `batch_size = 2`: GPU 메모리에 맞게 조정
- `lr_drop = 40`: Learning rate decay epoch
- `save_checkpoint_interval = 5`: 5 epoch마다 체크포인트 저장

---

## 예상 학습 시간

| 설정 | 시간 (1 GPU, V100 기준) |
|------|------------------------|
| 12 epochs | ~3-4시간 |
| 50 epochs | ~12-15시간 |

---

## 학습 모니터링

```bash
# TensorBoard (별도 설치 필요)
tensorboard --logdir logs/DINO_Product/R50-MS4

# 로그 확인
tail -f logs/DINO_Product/R50-MS4/log.txt
```

---

## Inference (학습 후)

```bash
# 체크포인트로 평가
python main.py \
    --eval \
    --resume logs/DINO_Product/R50-MS4/checkpoint0050.pth \
    -c config/DINO/DINO_4scale_product.py \
    --coco_path /mnt/d/Downloads/VISION-plj/NOVA-plj/data/coco_format
```

---

## 문제 해결

### CUDA Operators 컴파일 실패
```bash
# CUDA 버전 확인
nvcc --version

# GCC 버전 확인 (7.x 이상 권장)
gcc --version

# 환경 변수 설정
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

### Out of Memory (OOM)
- `batch_size` 줄이기 (config 파일 또는 `--options batch_size=1`)
- Gradient accumulation 사용
- Mixed precision training (`--amp`)

### 검증 성능 낮음
- **SAHI (Slicing Aided Hyper Inference)** 적용 고려
  - 검증 이미지가 원본 크기(1080x1440)이고 객체가 작으므로
  - Sliding window로 나누어 추론 후 NMS

---

## 다음 단계

1. **CUDA 환경에서 operators 컴파일**
2. **Pre-trained weight 다운로드** (선택):
   - [DINO-4scale R50 checkpoint](https://drive.google.com/drive/folders/1qD5m1NmK0kjE5hh-G17XUX751WsEG-h_?usp=sharing)
3. **학습 시작**
4. **SAHI로 검증 성능 개선**

---

## 참고 자료

- [DINO Paper (ICLR 2023)](https://arxiv.org/abs/2203.03605)
- [DINO GitHub](https://github.com/IDEA-Research/DINO)
- [SAHI GitHub](https://github.com/obss/sahi)
