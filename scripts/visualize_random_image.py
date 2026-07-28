"""Visualize a random image from train_cropped folder."""

import os
import random
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

# Get project root directory
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TRAIN_CROPPED_DIR = PROJECT_ROOT / "data" / "train_cropped"

def visualize_random_image():
    """Select and visualize a random image from train_cropped folder."""
    
    if not TRAIN_CROPPED_DIR.exists():
        print(f"Error: Directory not found: {TRAIN_CROPPED_DIR}")
        return
    
    # Get all image files
    image_files = [
        f for f in TRAIN_CROPPED_DIR.iterdir() 
        if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png']
    ]
    
    if not image_files:
        print(f"No images found in {TRAIN_CROPPED_DIR}")
        return
    
    # Select random image
    random_image = random.choice(image_files)
    print(f"Selected image: {random_image.name}")
    
    # Load and display image
    img = Image.open(random_image)
    
    # Create figure
    plt.figure(figsize=(10, 8))
    plt.imshow(img)
    plt.axis('off')
    plt.title(f"Random Image: {random_image.name}\nSize: {img.size}")
    plt.tight_layout()
    
    # Save visualization
    output_path = PROJECT_ROOT / "data" / "random_image_visualization.png"
    plt.savefig(output_path, bbox_inches='tight', dpi=150)
    print(f"Visualization saved to: {output_path}")
    
    # Show image
    plt.show()
    
    # Print image info
    print(f"\nImage Information:")
    print(f"  Filename: {random_image.name}")
    print(f"  Size: {img.size}")
    print(f"  Mode: {img.mode}")
    print(f"  Format: {img.format}")

if __name__ == "__main__":
    visualize_random_image()
