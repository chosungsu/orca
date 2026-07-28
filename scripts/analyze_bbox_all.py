import json
import os
import matplotlib.pyplot as plt
import numpy as np

# Paths
script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.join(os.path.dirname(script_dir), "data")
output_dir = os.path.join(root_dir, "others")
os.makedirs(output_dir, exist_ok=True)

datasets = {
    "train": os.path.join(root_dir, "example1_annotation_coco.json"),
    "valid": os.path.join(root_dir, "validation1_10_coco.json")
}

for name, annotation_file in datasets.items():
    if not os.path.exists(annotation_file):
        print(f"Skipping {annotation_file} (not found)")
        continue
        
    print(f"Processing {name}...")
    
    with open(annotation_file, 'r', encoding='utf-8') as f:
        coco = json.load(f)

    widths = []
    heights = []

    for ann in coco['annotations']:
        bbox = ann['bbox']
        widths.append(bbox[2])
        heights.append(bbox[3])

    # Save statistics
    stats = {
        "width_mean": float(np.mean(widths)),
        "width_std": float(np.std(widths)),
        "width_min": float(np.min(widths)),
        "width_max": float(np.max(widths)),
        "height_mean": float(np.mean(heights)),
        "height_std": float(np.std(heights)),
        "height_min": float(np.min(heights)),
        "height_max": float(np.max(heights)),
        "count": len(widths)
    }

    output_file = os.path.join(output_dir, f"bbox_distribution_{name}.json")
    with open(output_file, 'w') as f:
        json.dump(stats, f, indent=4)
    print(f"Stats saved to {output_file}")

    # Plot histogram
    plt.figure(figsize=(10, 5))
    plt.hist(widths, bins=50, alpha=0.5, label='Width')
    plt.hist(heights, bins=50, alpha=0.5, label='Height')
    plt.title(f"Distribution of Bounding Box ({name})")
    plt.xlabel("Pixels")
    plt.ylabel("Frequency")
    plt.legend()
    plot_path = os.path.join(output_dir, f"bbox_histogram_{name}.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"Histogram saved to {plot_path}")
