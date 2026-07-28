import json
import sys
from collections import Counter
from pathlib import Path

# 경로 설정
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
ANNOTATION_PATH = PROJECT_DIR / "data" / "example1_annotation_coco.json"
OUTPUT_DIR = PROJECT_DIR / "data" / "others"
OUTPUT_PATH = OUTPUT_DIR / "analyze_objects_result.txt"


def build_report(coco):
    lines = []
    cat_map = {c["id"]: c["name"] for c in coco["categories"]}
    counts = Counter(ann["category_id"] for ann in coco["annotations"])

    lines.append(f"총 이미지 수: {len(coco['images'])}")
    lines.append(f"총 어노테이션(객체) 수: {len(coco['annotations'])}")
    lines.append(f"카테고리 수: {len(coco['categories'])}")
    lines.append("")

    lines.append(f"{'카테고리 ID':<12} {'객체명':<40} {'개수':>6}")
    lines.append("-" * 60)
    for cat_id, count in sorted(counts.items()):
        name = cat_map.get(cat_id, f"알 수 없음({cat_id})")
        lines.append(f"{cat_id:<12} {name:<40} {count:>6}")

    total = sum(counts.values())
    lines.append("-" * 60)
    lines.append(f"{'합계':<53} {total:>6}")

    lines.append("")
    lines.append("=== 이미지별 객체 수 분포 ===")
    img_counts = Counter()
    for ann in coco["annotations"]:
        img_counts[ann["image_id"]] += 1

    img_dist = Counter(img_counts.values())
    for num_objects, num_images in sorted(img_dist.items()):
        lines.append(f"  객체 {num_objects}개: {num_images}장")

    return "\n".join(lines)


def main():
    with open(ANNOTATION_PATH, "r", encoding="utf-8") as f:
        coco = json.load(f)

    report = build_report(coco)

    # 콘솔 출력
    print(report)

    # 파일 저장
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n결과 저장 완료: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
