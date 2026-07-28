# DINO CPU Training Guide - Korean Product Detection

## ✅ CPU 환경 구축 완료!

### 변경 사항
1. **CUDA operators 우회**: CPU fallback으로 순수 PyTorch 구현 사용
2. **Config 최적화**: batch_size=1, epochs=10 (테스트용)
3. **학습 스크립트**: CPU 전용 옵션 추가

---

## 환경 테스트

```bash
cd /mnt/d/Downloads/VISION-plj/NOVA-plj/nova/DINO
python test_cpu_setup.py
```

모든 테스트가 ✓로 표시되어야 합니다.

---

## 학습 시작

### 1. 빠른 테스트 (10 epochs)

```bash
cd /mnt/d/Downloads/VISION-plj/NOVA-plj/nova/DINO
bash scripts/DINO_train_product.sh
```

**설정**:
- Epochs: 10
- Batch size: 1
- LR drop: 8 epoch
- Checkpoint 저장: 2 epoch마다

**예상 시간**: 
- CPU (Intel i7-12700): ~10-15시간
- CPU (AMD Ryzen 5950X): ~8-12시간

### 2. 본격 학습 (50 epochs)

Config 파일 수정:

```bash
nano config/DINO/DINO_4scale_product.py
```

다음 값 변경:
```python
epochs = 50          # 10 → 50
lr_drop = 40         # 8 → 40
save_checkpoint_interval = 5  # 2 → 5
```

**예상 시간**: ~50-70시간

---

## 학습 모니터링

### 로그 확인

```bash
tail -f logs/DINO_Product/R50-MS4-CPU/log.txt
```

### 체크포인트 확인

```bash
ls -lh logs/DINO_Product/R50-MS4-CPU/checkpoint*.pth
```

---

## CPU 성능 최적화 팁

### 1. PyTorch 스레드 수 설정

```bash
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
bash scripts/DINO_train_product.sh
```

### 2. 메모리 사용량 모니터링

```bash
# 학습 중 메모리 사용량 확인
watch -n 1 free -h
```

### 3. Batch Accumulation (선택)

메모리가 충분하면 gradient accumulation 사용:

`main.py`에서:
```python
# Accumulate gradients over N steps
if (iter + 1) % N == 0:
    optimizer.step()
    optimizer.zero_grad()
```

---

## 문제 해결

### Out of Memory

**증상**: 
```
RuntimeError: [enforce fail at CPUAllocator.cpp:...]
```

**해결**:
1. 이미지 크기 줄이기 (config에서 `data_aug_max_size` 감소)
2. batch_size=1 확인
3. 백그라운드 프로세스 종료

### 학습이 너무 느림

**CPU 학습은 원래 느립니다!** 

| 설정 | GPU (V100) | CPU (i7-12700) |
|------|------------|---------------|
| 1 epoch | ~15분 | ~60-90분 |
| 10 epochs | ~2.5시간 | ~12-15시간 |
| 50 epochs | ~12시간 | ~60-75시간 |

**권장**:
- 초반 몇 epoch만 CPU로 테스트
- 본격 학습은 GPU 환경으로 이전
- 또는 Google Colab (무료 GPU) 사용

---

## Evaluation

학습 완료 후 평가:

```bash
python main.py \
    --eval \
    --resume logs/DINO_Product/R50-MS4-CPU/checkpoint0010.pth \
    -c config/DINO/DINO_4scale_product.py \
    --coco_path /mnt/d/Downloads/VISION-plj/NOVA-plj/data/coco_format \
    --device cpu
```

---

## 다음 단계

### 1. SAHI로 검증 성능 향상

검증 이미지가 1080x1440이고 객체가 작으므로 SAHI 적용 권장:

```bash
pip install sahi

# SAHI inference
sahi predict \
    --model_path logs/DINO_Product/R50-MS4-CPU/checkpoint0010.pth \
    --model_config_path config/DINO/DINO_4scale_product.py \
    --source /mnt/d/Downloads/VISION-plj/NOVA-plj/data/valid/ \
    --slice_height 640 \
    --slice_width 640 \
    --overlap_height_ratio 0.2 \
    --overlap_width_ratio 0.2
```

### 2. GPU 환경으로 전환

CPU로 초기 테스트 완료 후, GPU 환경에서 본격 학습:

1. CUDA 환경 준비
2. PyTorch CUDA 버전 설치
3. CUDA operators 컴파일:
   ```bash
   cd models/dino/ops
   python setup.py build install
   python test.py
   ```
4. Config 수정 (epochs=50, batch_size=2)
5. GPU 학습:
   ```bash
   bash scripts/DINO_train.sh /path/to/coco_format
   ```

---

## 참고

- **수정된 파일**:
  - `models/dino/ops/functions/ms_deform_attn_func.py` (CPU fallback 추가)
  - `models/dino/ops/functions/__init__.py` (export 추가)
  - `config/DINO/DINO_4scale_product.py` (CPU 최적화)
  - `scripts/DINO_train_product.sh` (CPU 옵션)

- **테스트 스크립트**: `test_cpu_setup.py`

- **원본 백업**: 원본 파일은 `.bak` 확장자로 백업 (필요시 복원)

---

## 성능 예상

### CPU 학습 결과 (참고용)

| Metric | 10 epochs (CPU) | 50 epochs (GPU) |
|--------|----------------|----------------|
| Train mAP | ~5-15% | ~35-45% |
| Val mAP | ~3-10% | ~25-35% |
| 학습 시간 | ~12-15h | ~12-15h |

**CPU는 proof-of-concept용**으로만 권장합니다.

---

## 요약

✅ CPU 환경 구축 완료  
✅ 테스트 통과 (`test_cpu_setup.py`)  
✅ 학습 준비 완료 (`bash scripts/DINO_train_product.sh`)  

⚠️ CPU 학습은 매우 느립니다 (GPU 대비 100-200배)  
💡 초기 테스트만 CPU로, 본격 학습은 GPU 권장
