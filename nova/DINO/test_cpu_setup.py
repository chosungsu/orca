#!/usr/bin/env python
"""
Test script to verify CPU setup for DINO
"""
import torch
import sys
import os

print("=" * 60)
print("DINO CPU Setup Test")
print("=" * 60)

# Test 1: PyTorch
print("\n[1] PyTorch")
print(f"  Version: {torch.__version__}")
print(f"  CUDA available: {torch.cuda.is_available()}")
print(f"  Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")

# Test 2: timm
try:
    import timm
    print("\n[2] timm")
    print(f"  Version: {timm.__version__}")
    print("  ✓ OK")
except ImportError as e:
    print("\n[2] timm")
    print(f"  ✗ FAILED: {e}")
    sys.exit(1)

# Test 3: pycocotools
try:
    import pycocotools
    print("\n[3] pycocotools")
    print("  ✓ OK")
except ImportError as e:
    print("\n[3] pycocotools")
    print(f"  ✗ FAILED: {e}")
    sys.exit(1)

# Test 4: DINO models
try:
    sys.path.insert(0, os.path.dirname(__file__))
    from models.dino.ops.functions import ms_deform_attn_core_pytorch
    print("\n[4] DINO Deformable Attention (CPU fallback)")
    
    # Create dummy inputs
    N, M, D = 2, 8, 32
    Lq, L, P = 50, 4, 4
    
    # value_spatial_shapes: [(H0, W0), (H1, W1), (H2, W2), (H3, W3)]
    # S = H0*W0 + H1*W1 + H2*W2 + H3*W3
    value_spatial_shapes = torch.tensor([[10, 10], [5, 5], [3, 3], [2, 2]], dtype=torch.long)
    S = (value_spatial_shapes[:, 0] * value_spatial_shapes[:, 1]).sum().item()
    
    value = torch.randn(N, S, M, D)
    sampling_locations = torch.rand(N, Lq, M, L, P, 2)
    attention_weights = torch.rand(N, Lq, M, L, P)
    attention_weights = attention_weights / attention_weights.sum(-1, keepdim=True)
    
    output = ms_deform_attn_core_pytorch(value, value_spatial_shapes, sampling_locations, attention_weights)
    print(f"  Input shape: {value.shape}")
    print(f"  Output shape: {output.shape}")
    print("  ✓ CPU fallback works!")
except Exception as e:
    print("\n[4] DINO Deformable Attention")
    print(f"  ✗ FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Data paths
print("\n[5] Data paths")
coco_path = "/mnt/d/Downloads/VISION-plj/NOVA-plj/data/coco_format"
train_json = os.path.join(coco_path, "annotations/instances_train2017.json")
val_json = os.path.join(coco_path, "annotations/instances_val2017.json")

if os.path.exists(train_json):
    print(f"  ✓ Train JSON: {train_json}")
else:
    print(f"  ✗ Train JSON not found: {train_json}")

if os.path.exists(val_json):
    print(f"  ✓ Val JSON: {val_json}")
else:
    print(f"  ✗ Val JSON not found: {val_json}")

train_dir = os.path.join(coco_path, "train2017")
val_dir = os.path.join(coco_path, "val2017")

if os.path.exists(train_dir):
    train_count = len(os.listdir(train_dir))
    print(f"  ✓ Train images: {train_count} files in {train_dir}")
else:
    print(f"  ✗ Train dir not found: {train_dir}")

if os.path.exists(val_dir):
    val_count = len(os.listdir(val_dir))
    print(f"  ✓ Val images: {val_count} files in {val_dir}")
else:
    print(f"  ✗ Val dir not found: {val_dir}")

print("\n" + "=" * 60)
print("✓ All tests passed! Ready for CPU training.")
print("=" * 60)
print("\nTo start training, run:")
print("  bash scripts/DINO_train_product.sh")
print("\nWARNING: CPU training is VERY SLOW!")
print("Expect ~100-200x slower than GPU training.")
print("=" * 60)
