import json
import collections
import os

# 파일 경로 설정
data_dir = "../data"
json_path = os.path.join(data_dir, "example1_annotation_coco.json")
output_dir = os.path.join(data_dir, "others")

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

with open(json_path, 'r') as f:
    data = json.load(f)

# 클래스별 카운트 (데이터셋의 어노테이션 기준)
counts = collections.Counter([ann['category_id'] for ann in data['annotations']])

base_classes = []
novel_classes = []
base_names = []
novel_names = []

categories = {cat['id']: cat['name'] for cat in data['categories']}

for cat_id, name in categories.items():
    count = counts.get(cat_id, 0)
    if count >= 5:
        base_classes.append(cat_id)
        base_names.append(name)
    else:
        novel_classes.append(cat_id)
        novel_names.append(name)

# 결과 출력
print(f"Total Categories: {len(categories)}")
print(f"Base Classes (>= 5 images): {len(base_classes)}")
print(f"Novel Classes (< 5 images): {len(novel_classes)}")

# 결과를 파일로 저장하여 후속 작업에 사용
output_json = os.path.join(output_dir, "class_split.json")
with open(output_json, "w") as f:
    json.dump({
        "base_classes": base_classes,
        "novel_classes": novel_classes,
        "base_names": base_names,
        "novel_names": novel_names
    }, f, indent=4)
print(f"\nResults saved to {output_json}")
