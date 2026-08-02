# ============================================================
# 📸 COCO JSON 기반 BBox + Margin Crop + JSON 자동 수정
# ============================================================
import rembg
from rembg import remove
import cv2
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm
import json
# ================================================================
# Step 1: COCO JSON 로드 및 이미지별 bbox 수집
# ================================================================
JSON_PATH = "/data/example1_annotation_coco_remapped.json"
INPUT_DIR = "/data/train"
OUTPUT_JSON = "/data/example1_annotation_coco_remapped_cropped.json"

print("✓ COCO JSON 로드 중...")
with open(JSON_PATH, 'r', encoding='utf-8') as f:
    coco = json.load(f)

# 이미지 ID → 파일명 매핑
id_to_filename = {img['id']: img['file_name'] for img in coco['images']}

# 이미지 ID → bbox 리스트 매핑
image_to_bboxes = {}
for img_info in coco['images']:
    image_to_bboxes[img_info['id']] = []

for ann in coco['annotations']:
    img_id = ann['image_id']
    bbox = ann['bbox']  # [x, y, w, h] (COCO 형식)
    if img_id in image_to_bboxes:
        image_to_bboxes[img_id].append(bbox)

print(f"✓ COCO JSON 로드 완료: {len(coco['images'])}개 이미지, {len(coco['annotations'])}개 annotation\n")

# ================================================================
# Step 2: 이미지별 bbox → crop 좌표 계산
# ================================================================
def get_crop_bbox_from_coco(coco_bboxes, img_shape, margin=20):
    """
    COCO bbox 리스트에서 전체를 포함하는 crop 영역 계산
    
    Args:
        coco_bboxes: [[x, y, w, h], ...] COCO 형식 bbox 리스트
        img_shape: (H, W, C) 이미지 형태
        margin: 추가할 margin (px)
    
    Returns:
        (x1, y1, x2, y2): crop 좌표 (이미지 좌표계)
        (new_w, new_h): crop 후 이미지 크기
    """
    if not coco_bboxes:
        # bbox가 없으면 원본 반환
        return (0, 0, img_shape[1], img_shape[0]), (img_shape[1], img_shape[0])
    
    h, w = img_shape[0], img_shape[1]
    
    # 모든 bbox를 포함하는 최소 bounding box 찾기
    all_x1 = []
    all_y1 = []
    all_x2 = []
    all_y2 = []
    
    for bbox in coco_bboxes:
        x, y, w_bbox, h_bbox = bbox
        all_x1.append(x)
        all_y1.append(y)
        all_x2.append(x + w_bbox)
        all_y2.append(y + h_bbox)
    
    min_x = min(all_x1)
    min_y = min(all_y1)
    max_x = max(all_x2)
    max_y = max(all_y2)
    
    # ⭐ Margin 추가 (경계 안에서)
    x1 = max(0, min_x - margin)
    y1 = max(0, min_y - margin)
    x2 = min(w, max_x + margin)
    y2 = min(h, max_y + margin)
    
    crop_w = x2 - x1
    crop_h = y2 - y1
    
    return (x1, y1, x2, y2), (crop_w, crop_h)

# ================================================================
# Step 3: 이미지 crop 및 통계 수집
# ================================================================
img_paths = sorted(Path(INPUT_DIR).glob("*.jpg"))
print(f"처리 대상: {len(img_paths)}개 이미지")
print(f"저장 경로: 원본 위치 (덮어쓰기)")
print(f"Margin: 20px\n")

failed = []
coords_map = {}  # 좌표 변환 기록
stats = {
    'total': len(img_paths),
    'success': 0,
    'failed': 0,
    'avg_reduction_pct': 0,
    'min_reduction_pct': 100,
    'max_reduction_pct': 0
}

reductions = []

for img_path in tqdm(img_paths, desc="BBox 기반 Crop 중"):
    try:
        # 파일명으로 COCO 이미지 ID 찾기
        filename = img_path.name
        img_id = None
        for iid, fname in id_to_filename.items():
            if fname == filename:
                img_id = iid
                break
        
        if img_id is None:
            # JSON에 없는 이미지 (원본 유지)
            img = cv2.imread(str(img_path))
            if img is None:
                failed.append(filename)
                continue
            
            orig_size = img.shape
            coords_map[filename] = {
                "orig_size": (orig_size[1], orig_size[0]),
                "crop_bbox": (0, 0, orig_size[1], orig_size[0]),
                "crop_size": (orig_size[1], orig_size[0]),
                "reduction_pct": 0.0,
                "status": "no_annotation"
            }
            stats['success'] += 1
            continue
        
        # COCO JSON에서 bbox 가져오기
        coco_bboxes = image_to_bboxes.get(img_id, [])
        
        # 이미지 로드
        img = cv2.imread(str(img_path))
        if img is None:
            failed.append(filename)
            continue
        
        orig_size = img.shape  # (H, W, C)
        
        # ⭐ Crop 좌표 계산
        (x1, y1, x2, y2), (crop_w, crop_h) = get_crop_bbox_from_coco(
            coco_bboxes, orig_size, margin=20
        )
        
        # Crop 실행
        img_cropped = img[y1:y2, x1:x2, :]
        
        # 통계 계산
        reduction = (1 - (crop_h * crop_w) / (orig_size[0] * orig_size[1])) * 100
        reductions.append(reduction)
        stats['min_reduction_pct'] = min(stats['min_reduction_pct'], reduction)
        stats['max_reduction_pct'] = max(stats['max_reduction_pct'], reduction)
        
        # ⭐ 원본 위치에 덮어쓰기
        cv2.imwrite(str(img_path), img_cropped)
        
        # 좌표 변환 기록
        coords_map[filename] = {
            "orig_size": (orig_size[1], orig_size[0]),  # (W, H)
            "crop_bbox": (x1, y1, x2, y2),  # (x_min, y_min, x_max, y_max)
            "crop_size": (crop_w, crop_h),  # (W, H)
            "reduction_pct": round(reduction, 1),
            "num_objects": len(coco_bboxes)
        }
        
        stats['success'] += 1
        
    except Exception as e:
        failed.append(f"{filename} ({str(e)})")
        stats['failed'] += 1

stats['avg_reduction_pct'] = round(np.mean(reductions) if reductions else 0, 1)

# ================================================================
# 📊 Crop 결과 출력
# ================================================================
print(f"\n{'='*60}")
print(f"✓ BBox 기반 Crop 완료!")
print(f"{'='*60}")
print(f"총 처리: {stats['success']}/{stats['total']}개")
print(f"성공: {stats['success']}개")
print(f"실패: {stats['failed']}개")
print(f"\n📊 Crop 통계:")
print(f"  평균 픽셀 감소: {stats['avg_reduction_pct']}%")
print(f"  최소 감소: {stats['min_reduction_pct']:.1f}%")
print(f"  최대 감소: {stats['max_reduction_pct']:.1f}%")
print(f"\n저장 위치: {INPUT_DIR} (덮어쓰기)")

if failed:
    print(f"\n✗ 실패 목록:")
    for f in failed[:10]:
        print(f"  - {f}")

# ================================================================
# 💾 좌표 변환 기록 저장 (JSON)
# ================================================================
coords_json_path = os.path.join(INPUT_DIR, "crop_coords.json")
with open(coords_json_path, 'w', encoding='utf-8') as f:
    json.dump(coords_map, f, ensure_ascii=False, indent=2)

print(f"\n✓ 좌표 변환 기록 저장: {coords_json_path}")

# ================================================================
# 📋 샘플 좌표 확인 (bbox가 있는 이미지만)
# ================================================================
print(f"\n📋 샘플 좌표 (bbox 있는 이미지, 첫 5개):")
count = 0
for fname, coords in coords_map.items():
    if 'num_objects' in coords and coords['num_objects'] > 0 and count < 5:
        x1, y1, x2, y2 = coords['crop_bbox']
        print(f"  {count+1}. {fname}")
        print(f"     원본: {coords['orig_size']} → crop: {coords['crop_size']}")
        print(f"     bbox 좌표: ({x1}, {y1}) ~ ({x2}, {y2})")
        print(f"     객체 수: {coords['num_objects']} | 감소율: {coords['reduction_pct']}%")
        count += 1

# ================================================================
# ================================================================
# 🔄 COCO JSON 어노테이션 수정 (이미지 crop 후 자동 실행)
# ================================================================
# ================================================================
print(f"\n{'='*60}")
print(f"✓ COCO JSON 어노테이션 수정 중...")
print(f"{'='*60}\n")

# 이미지 크기 업데이트 + bbox 좌표 변환
modified_images = 0
modified_annotations = 0
removed_annotations = 0

for img_info in coco['images']:
    fname = img_info['file_name']
    if fname in coords_map:
        coords = coords_map[fname]
        x1, y1, x2, y2 = coords['crop_bbox']
        new_w, new_h = coords['crop_size']
        
        # 이미지 크기 업데이트
        img_info['width'] = new_w
        img_info['height'] = new_h
        modified_images += 1

# Annotation bbox 변환
for ann in coco['annotations']:
    img_id = ann['image_id']
    
    # 이미지 정보 찾기
    img_info = None
    for img in coco['images']:
        if img['id'] == img_id:
            img_info = img
            break
    
    if img_info is None:
        continue
    
    fname = img_info['file_name']
    
    if fname in coords_map:
        coords = coords_map[fname]
        x1, y1, x2, y2 = coords['crop_bbox']
        
        # 원본 bbox
        bbox = ann['bbox']  # [x, y, w, h]
        orig_x, orig_y, orig_w, orig_h = bbox
        
        # Crop 좌표계로 변환
        new_x = max(0, orig_x - x1)
        new_y = max(0, orig_y - y1)
        new_x2 = min(x2 - x1, orig_x + orig_w - x1)
        new_y2 = min(y2 - y1, orig_y + orig_h - y1)
        
        new_w = max(0, new_x2 - new_x)
        new_h = max(0, new_y2 - new_y)
        
        # bbox가 crop 영역 안에 있으면 유지, 아니면 제거
        if new_w > 0 and new_h > 0:
            ann['bbox'] = [new_x, new_y, new_w, new_h]
            ann['area'] = new_w * new_h
            modified_annotations += 1
        else:
            # 제거된 객체: iscrowd=1로 표시
            ann['iscrowd'] = 1
            removed_annotations += 1

# ================================================================
# 💾 수정된 COCO JSON 저장
# ================================================================
with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
    json.dump(coco, f, ensure_ascii=False, indent=2)

print(f"{'='*60}")
print(f"✓ COCO JSON 수정 완료!")
print(f"{'='*60}")
print(f"수정된 이미지: {modified_images}개")
print(f"수정된 annotation: {modified_annotations}개")
print(f"제거된 annotation: {removed_annotations}개 (iscrowd=1로 표시)")
print(f"\n출력 경로: {OUTPUT_JSON}")
print(f"\n다음 훈련 시 사용: example1_annotation_coco_remapped_cropped.json")

# ================================================================
# 📊 최종 통계
# ================================================================
print(f"\n{'='*60}")
print(f"📊 전체 처리 완료 요약")
print(f"{'='*60}")
print(f"✓ 이미지 crop: {stats['success']}/{stats['total']}개 성공")
print(f"  - 평균 픽셀 감소: {stats['avg_reduction_pct']}%")
print(f"  - 감소율 범위: {stats['min_reduction_pct']:.1f}% ~ {stats['max_reduction_pct']:.1f}%")
print(f"✓ JSON 수정: {modified_images}개 이미지, {modified_annotations}개 annotation")
print(f"✓ 출력 파일: {OUTPUT_JSON}")
print(f"\n🎯 다음 단계:")
print(f"  1. 훈련 스크립트의 JSON 경로를 다음으로 변경:")
print(f"     JSON_PATH = '{OUTPUT_JSON}'")
print(f"  2. 훈련 시작: python train.py --json {OUTPUT_JSON}")
