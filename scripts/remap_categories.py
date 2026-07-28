import json
import os
import re

def remap_categories(json_path, output_path):
    print(f"Processing {json_path}...")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 1. Identify all used category IDs in annotations
    used_ids = set()
    for ann in data['annotations']:
        used_ids.add(ann['category_id'])
    
    # Sort them to map 1, 2, 3...
    sorted_ids = sorted(list(used_ids))
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(sorted_ids, 1)}

    # 2. Update annotations and image file names
    pattern = re.compile(r"^(\d+)\) (.*\.jpg)$")
    
    for img in data['images']:
        filename = img['file_name']
        match = pattern.match(filename)
        if match:
            old_id = int(match.group(1))
            suffix = match.group(2)
            if old_id in old_to_new:
                img['file_name'] = f"{old_to_new[old_id]}) {suffix}"

    for ann in data['annotations']:
        if ann['category_id'] in old_to_new:
            ann['category_id'] = old_to_new[ann['category_id']]

    # 3. Update categories list
    new_categories = []
    for cat in data['categories']:
        old_id = cat['id']
        if old_id in old_to_new:
            cat['id'] = old_to_new[old_id]
            new_categories.append(cat)
    
    data['categories'] = new_categories

    # 4. Save JSON with ensure_ascii=False to preserve Korean
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    print(f"Saved remapped JSON to {output_path}")
    return old_to_new

def rename_files(directory, mapping):
    print(f"Renaming files in {directory}...")
    # Regex to capture "ID) ..." format
    pattern = re.compile(r"^(\d+)\) (.*\.jpg)$")
    
    if not os.path.exists(directory):
        print(f"Directory not found: {directory}")
        return

    for filename in os.listdir(directory):
        match = pattern.match(filename)
        if match:
            old_id = int(match.group(1))
            suffix = match.group(2)
            
            if old_id in mapping:
                new_id = mapping[old_id]
                new_filename = f"{new_id}) {suffix}"
                
                if filename != new_filename:
                    os.rename(os.path.join(directory, filename), 
                              os.path.join(directory, new_filename))
                    print(f"Renamed: {filename} -> {new_filename}")

if __name__ == "__main__":
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # 1. Process example1_annotation_coco
    path1 = os.path.join(root_dir, "data", "example1_annotation_coco.json")
    out1 = os.path.join(root_dir, "data", "example1_annotation_coco_remapped.json")
    mapping = remap_categories(path1, out1)
    
    # 2. Process validation1_10_coco
    path2 = os.path.join(root_dir, "data", "validation1_10_coco.json")
    out2 = os.path.join(root_dir, "data", "validation1_10_coco_remapped.json")
    remap_categories(path2, out2)
    
    # 3. Rename files in train and valid
    rename_files(os.path.join(root_dir, "data", "train"), mapping)
    rename_files(os.path.join(root_dir, "data", "valid"), mapping)

    print("\nMapping created (Old -> New):")
    print(mapping)
