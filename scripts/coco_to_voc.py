import json
import os
import argparse
from xml.etree.ElementTree import Element, SubElement, tostring
from xml.dom import minidom
import shutil
from pathlib import Path

def prettify(elem):
    """Return a pretty-printed XML string for the Element."""
    rough_string = tostring(elem, 'utf-8')
    reparsed = minidom.parseString(rough_string)
    return reparsed.toprettyxml(indent="  ")

def coco_to_voc(coco_json_path, image_dir, output_dir):
    # Load COCO JSON
    with open(coco_json_path, 'r') as f:
        data = json.load(f)

    # Create VOC directories
    voc_root = os.path.join(output_dir, 'VOC2007')
    ann_dir = os.path.join(voc_root, 'Annotations')
    img_dir = os.path.join(voc_root, 'JPEGImages')
    set_dir = os.path.join(voc_root, 'ImageSets', 'Main')
    
    os.makedirs(ann_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(set_dir, exist_ok=True)

    # Mapping category_id to category_name
    categories = {cat['id']: cat['name'] for cat in data['categories']}
    
    # Group annotations by image_id
    image_id_to_anns = {}
    for ann in data['annotations']:
        img_id = ann['image_id']
        if img_id not in image_id_to_anns:
            image_id_to_anns[img_id] = []
        image_id_to_anns[img_id].append(ann)

    # Process each image
    image_names = []
    for img in data['images']:
        img_id = img['id']
        file_name = img['file_name']
        width = img['width']
        height = img['height']
        
        # XML root
        root = Element('annotation')
        SubElement(root, 'folder').text = 'VOC2007'
        SubElement(root, 'filename').text = file_name
        
        source = SubElement(root, 'source')
        SubElement(source, 'database').text = 'COCO to VOC'
        
        size = SubElement(root, 'size')
        SubElement(size, 'width').text = str(width)
        SubElement(size, 'height').text = str(height)
        SubElement(size, 'depth').text = '3'
        
        SubElement(root, 'segmented').text = '0'
        
        # Get annotations for this image
        anns = image_id_to_anns.get(img_id, [])
        for ann in anns:
            cat_name = categories[ann['category_id']]
            bbox = ann['bbox'] # [x, y, width, height]
            
            obj = SubElement(root, 'object')
            SubElement(obj, 'name').text = cat_name
            SubElement(obj, 'pose').text = 'Unspecified'
            SubElement(obj, 'truncated').text = '0'
            SubElement(obj, 'difficult').text = '0'
            
            bbox_elem = SubElement(obj, 'bndbox')
            SubElement(bbox_elem, 'xmin').text = str(int(bbox[0]))
            SubElement(bbox_elem, 'ymin').text = str(int(bbox[1]))
            SubElement(bbox_elem, 'xmax').text = str(int(bbox[0] + bbox[2]))
            SubElement(bbox_elem, 'ymax').text = str(int(bbox[1] + bbox[3]))
            
        # Save XML
        xml_name = os.path.splitext(file_name)[0] + '.xml'
        with open(os.path.join(ann_dir, xml_name), 'w') as f:
            f.write(prettify(root))
            
        # Copy image
        src_img_path = os.path.join(image_dir, file_name)
        dst_img_path = os.path.join(img_dir, file_name)
        if os.path.exists(src_img_path):
            shutil.copy(src_img_path, dst_img_path)
            image_names.append(os.path.splitext(file_name)[0])
        else:
            print(f"Warning: Image {src_img_path} not found.")

    # Create trainval.txt
    with open(os.path.join(set_dir, 'trainval.txt'), 'w') as f:
        for name in image_names:
            f.write(name + '\n')
            
    print(f"Successfully converted {len(image_names)} images to VOC format.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert COCO JSON to PASCAL VOC XML')
    parser.add_argument('--json', type=str, required=True, help='Path to COCO JSON file')
    parser.add_argument('--img_dir', type=str, required=True, help='Path to source image directory')
    default_output = str(Path(__file__).resolve().parent.parent / "data" / "voc")
    parser.add_argument('--output_dir', type=str, default=default_output, help='Path to output VOC directory')
    
    args = parser.parse_args()
    coco_to_voc(args.json, args.img_dir, args.output_dir)
