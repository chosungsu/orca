"""
visualize_bbox.py

COCO 주석의 bbox를 이미지 위에 시각화

사용법:
  python demo/visualize_bbox.py
  python demo/visualize_bbox.py --image data/synthetic_cutmix/debug_struct/synth_00001.jpg
  python demo/visualize_bbox.py --image-dir data/synthetic_cutmix/debug_struct/ --limit 5
"""

import argparse
import json
import os
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# ============================================================
# 설정
# ============================================================
PROJECT_ROOT = Path("/mnt/d/Downloads/VISION-plj/NOVA-plj")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "demo"
SYNTHETIC_JSON = PROJECT_ROOT / "data" / "synthetic_cutmix" / "synthetic_struct.json"
TRAIN_JSON = PROJECT_ROOT / "data" / "example1_annotation_coco.json"
FONT_PATH = "/home/chosungsu/.fonts/NanumGothic-Regular.ttf"

COLORS = [
    (255, 50, 50),    # 빨강
    (50, 200, 50),    # 초록
    (50, 100, 255),   # 파랑
    (255, 165, 0),    # 주황
    (180, 0, 255),    # 보라
    (0, 200, 200),    # 청록
    (255, 50, 255),   # 핑크
    (100, 100, 255),  # 연파랑
]


def load_json(path):
    with open(path) as f:
        return json.load(f)


def get_annotations_by_filename(json_data, filename):
    """파일명으로 해당 이미지의 주석 반환"""
    # 이미지 매핑
    img_id = None
    for img in json_data['images']:
        if img['file_name'] == filename or img['file_name'].replace('.jpg', '') in filename:
            img_id = img['id']
            break

    if img_id is None:
        return []

    # 주석 필터링
    anns = [a for a in json_data['annotations'] if a['image_id'] == img_id]
    return anns


def get_category_mapping(json_data):
    """카테고리 ID → 이름 매핑"""
    return {c['id']: c['name'] for c in json_data['categories']}


def draw_bboxes(img, annotations, cat_mapping, source="synthetic"):
    """이미지 위에 bbox를 그림"""
    draw = ImageDraw.Draw(img)

    # 폰트
    try:
        font = ImageFont.truetype(FONT_PATH, 16)
        font_small = ImageFont.truetype(FONT_PATH, 12)
    except Exception:
        font = ImageFont.load_default()
        font_small = font

    # 소스 정보 표시
    draw.rectangle([(0, 0), (img.width, 24)], fill=(0, 0, 0))
    draw.text((5, 3), f"Source: {source} | Objects: {len(annotations)}",
              fill=(255, 255, 255), font=font_small)

    for i, ann in enumerate(annotations):
        x, y, w, h = ann['bbox']
        cat_id = ann['category_id']
        cat_name = cat_mapping.get(cat_id, f"ID:{cat_id}")
        color = COLORS[i % len(COLORS)]

        # bbox 사각형
        draw.rectangle([(x, y), (x + w, y + h)], outline=color, width=3)

        # 라벨 배경
        label = f"[{i+1}] {cat_name}"
        text_w = len(label) * 9 + 10
        label_y = max(y - 22, 28)
        draw.rectangle([(x, label_y), (x + text_w, label_y + 20)], fill=color)
        draw.text((x + 5, label_y + 2), label, fill=(255, 255, 255), font=font_small)

    return img


def visualize_single(image_path, output_dir, source_json_data=None, train_json_data=None):
    """단일 이미지 시각화"""
    img = Image.open(image_path).convert('RGB')
    filename = os.path.basename(image_path)

    # 소스 결정 (합성 or 학습)
    anns = []
    source = "unknown"

    if source_json_data:
        anns = get_annotations_by_filename(source_json_data, filename)
        if anns:
            source = "synthetic"

    if not anns and train_json_data:
        anns = get_annotations_by_filename(train_json_data, filename)
        if anns:
            source = "train"

    # 카테고리 매핑
    cat_mapping = {}
    if source_json_data:
        cat_mapping.update(get_category_mapping(source_json_data))
    if train_json_data:
        cat_mapping.update(get_category_mapping(train_json_data))

    # bbox 그리기
    vis_img = draw_bboxes(img, anns, cat_mapping, source)

    # 저장
    out_filename = f"vis_{filename}"
    out_path = output_dir / out_filename
    vis_img.save(out_path, quality=95)

    print(f"  {filename} → {out_filename} ({len(anns)}개 객체)")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="COCO bbox 시각화")
    parser.add_argument("--image", type=str, help="단일 이미지 경로")
    parser.add_argument("--image-dir", type=str, help="이미지 디렉토리")
    parser.add_argument("--limit", type=int, default=5, help="생성할 이미지 수")
    args = parser.parse_args()

    output_dir = DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # JSON 로드
    source_json = load_json(SYNTHETIC_JSON) if SYNTHETIC_JSON.exists() else None
    train_json = load_json(TRAIN_JSON) if TRAIN_JSON.exists() else None

    print("=== bbox 시각화 ===")

    if args.image:
        # 단일 이미지
        visualize_single(args.image, output_dir, source_json, train_json)

    elif args.image_dir:
        # 디렉토리 내 이미지들
        img_dir = Path(args.image_dir)
        images = sorted([f for f in img_dir.iterdir()
                        if f.suffix.lower() in ('.jpg', '.jpeg', '.png')])

        print(f"  이미지 디렉토리: {img_dir}")
        print(f"  총 이미지: {len(images)}장")
        print(f"  시각화: {args.limit}장")

        for img_path in images[:args.limit]:
            visualize_single(str(img_path), output_dir, source_json, train_json)

    else:
        # 기본: 합성 이미지 5장
        if source_json:
            print("  기본 모드: 합성 이미지 5장 시각화")
            images = sorted([img['file_name'] for img in source_json['images']])[:args.limit]
            for fname in images:
                img_path = PROJECT_ROOT / "data" / "synthetic_cutmix" / "debug_struct" / fname
                if img_path.exists():
                    visualize_single(str(img_path), output_dir, source_json, train_json)
        else:
            print("  오류: JSON 파일을 찾을 수 없습니다.")
            return

    print(f"\n완료! 출력: {output_dir}")


if __name__ == '__main__':
    main()
