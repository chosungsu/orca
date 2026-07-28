import json
import copy
import os


def remap_validation_to_full_categories(full_json_path: str, val_json_path: str, output_path: str) -> None:
    """Remap validation COCO to use full (example1) category IDs.

    - annotations[].category_id: validation category id -> full category id (by category name)
    - categories: replaced with full categories (id/name/supercategory)
    - images[].file_name: left untouched
    """
    with open(full_json_path, "r", encoding="utf-8") as f:
        full = json.load(f)

    with open(val_json_path, "r", encoding="utf-8") as f:
        val = json.load(f)

    full_categories = full.get("categories", [])
    val_categories = val.get("categories", [])

    if not full_categories:
        raise ValueError(f"Full JSON has no categories: {full_json_path}")
    if not val_categories:
        raise ValueError(f"Validation JSON has no categories: {val_json_path}")

    # Guardrail: this script must not change images file_name.
    val_images = val.get("images", [])
    original_file_names = [img.get("file_name") for img in val_images]

    # Map by category name to ensure ID consistency.
    name_to_full_id = {c["name"]: c["id"] for c in full_categories}
    val_id_to_name = {c["id"]: c["name"] for c in val_categories}

    missing = [name for name in val_id_to_name.values() if name not in name_to_full_id]
    if missing:
        raise ValueError(
            "Some validation category names are missing in full categories (showing up to 10): "
            + ", ".join(missing[:10])
        )

    # Remap annotation category_ids to full category_ids.
    ann_remapped = 0
    for ann in val.get("annotations", []):
        old_cid = ann["category_id"]
        name = val_id_to_name.get(old_cid)
        if name is None:
            raise ValueError(f"Annotation has category_id not present in val categories: {old_cid}")
        new_cid = name_to_full_id[name]
        if new_cid != old_cid:
            ann["category_id"] = new_cid
            ann_remapped += 1

    # Replace categories list with the full categories.
    val["categories"] = copy.deepcopy(full_categories)

    # Verify images.file_name untouched.
    new_file_names = [img.get("file_name") for img in val_images]
    if new_file_names != original_file_names:
        raise RuntimeError("images[].file_name changed unexpectedly; aborting to keep dataset consistent")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(val, f, ensure_ascii=False, indent=4)

    print("Done")
    print(f"Full categories: {len(full_categories)}")
    print(f"Val input categories: {len(val_categories)}")
    print(f"Val output categories: {len(val['categories'])}")
    print(f"Annotations remapped: {ann_remapped}")


if __name__ == "__main__":
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(root_dir, "data")
    
    full_json_path = os.path.join(data_dir, "example1_annotation_coco_remapped.json")
    val_json_path = os.path.join(data_dir, "validation1_10_coco_remapped.json")
    output_path = os.path.join(data_dir, "validation1_10_coco_remapped_ver2.json")

    remap_validation_to_full_categories(full_json_path, val_json_path, output_path)
