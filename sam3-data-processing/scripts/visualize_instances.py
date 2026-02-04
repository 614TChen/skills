#!/usr/bin/env python3
"""
Visualize detection results from output/instances_default.json
Display bbox and mask for images
Use pycocotools to correctly parse RLE masks

Support command line arguments for custom input/output paths and number of images to visualize
Colors are distinguished by category (category_id)
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageColor
import numpy as np
from pycocotools import mask as maskUtils


def key_to_rgb(value):
    """
    Generate a consistent RGB color from any key value using SHA256 hash.

    Args:
        value: The key value to generate color for (will be converted to string)

    Returns:
        (R, G, B) tuple color value
    """
    value_str = str(value)
    hash_object = hashlib.sha256(value_str.encode())
    hex_dig = hash_object.hexdigest()
    # Use the first 6 characters of the hash as the RGB values
    red = int(hex_dig[:2], 16)
    green = int(hex_dig[2:4], 16)
    blue = int(hex_dig[4:6], 16)
    return red, green, blue


def get_color_by_category(category_id, num_categories=None):
    """
    Return color based on category ID using hash-based color generation.

    Args:
        category_id: category ID
        num_categories: total number of categories (optional, for auto-adjusting color allocation)

    Returns:
        (R, G, B) tuple color value
    """
    return key_to_rgb(category_id)


def draw_bbox_and_mask(image, annotation, category_colors=None):
    """
    Draw bbox and mask on image
    Use pycocotools to correctly parse RLE masks
    Assign colors based on category

    Args:
        image: PIL Image object
        annotation: annotation dictionary
        category_colors: category to color mapping dictionary (optional)
    """
    draw = ImageDraw.Draw(image)

    # Get bbox [x, y, width, height]
    bbox = annotation['bbox']
    x, y, width, height = bbox

    # Get mask (RLE format)
    segmentation = annotation['segmentation']
    rle_mask = {
        'counts': segmentation['counts'],
        'size': segmentation['size']
    }

    # Get category ID
    category_id = annotation.get('category_id', 0)

    # Generate color
    if category_colors and category_id in category_colors:
        color = category_colors[category_id]
    else:
        color = get_color_by_category(category_id)

    # Use pycocotools to decode mask
    mask = maskUtils.decode(rle_mask)

    # Create colored mask
    mask_array = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    mask_array[mask == 1] = (*color, 100)  # Add transparency

    # Create image for mask
    mask_image = Image.fromarray(mask_array, mode='RGBA')
    image.paste(mask_image, (0, 0), mask_image)

    # Draw bbox border
    draw.rectangle([x, y, x + width, y + height], outline=color, width=2)

    # Add score and category info next to bbox
    score = annotation.get('score', 0)
    category_id = annotation.get('category_id', 0)
    text = f"cat:{category_id} {score:.2f}"
    draw.text((x, y - 10), text, fill=color)


def main():
    parser = argparse.ArgumentParser(
        description='Visualize detection results, display bbox and mask for images',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use default parameters
  python visualize_instances.py

  # Customize input and output paths
  python visualize_instances.py --json_path /path/to/instances.json --image_root /path/to/images --output_dir /path/to/output

  # Visualize at most 5 images
  python visualize_instances.py --max_images 5

  # Combined usage
  python visualize_instances.py --max_images 3 --output_dir ./viz_results
        """
    )

    # Add command line arguments
    parser.add_argument(
        '--json_path',
        type=str,
        required=True,
        help='Path to COCO format JSON file (default: %(default)s)'
    )
    parser.add_argument(
        '--image_root',
        type=str,
        required=True,
        help='Root directory path for images (default: %(default)s)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Output directory for visualization (default: %(default)s)'
    )
    parser.add_argument(
        '--max_images',
        type=int,
        default=10,
        help='Maximum number of images to visualize, 0 means no limit (default: %(default)s)'
    )
    parser.add_argument(
        '--grid_cols',
        type=int,
        default=2,
        help='Number of columns for combined visualization (default: %(default)s)'
    )
    parser.add_argument(
        '--random_seed',
        type=int,
        default=None,
        help='Random seed for reproducibility (default: None, not set)'
    )

    args = parser.parse_args()

    # Set random seed
    if args.random_seed is not None:
        np.random.seed(args.random_seed)
        import random
        random.seed(args.random_seed)

    print("=" * 60)
    print("Visualization parameter configuration:")
    print(f"  JSON file path: {args.json_path}")
    print(f"  Image root directory: {args.image_root}")
    print(f"  Output directory: {args.output_dir}")
    print(f"  Max visualization images: {args.max_images if args.max_images > 0 else 'unlimited'}")
    print(f"  Grid columns: {args.grid_cols}")
    if args.random_seed is not None:
        print(f"  Random seed: {args.random_seed}")
    print("=" * 60)

    # Validate input files
    if not os.path.exists(args.json_path):
        print(f"Error: JSON file does not exist {args.json_path}")
        return

    if not os.path.exists(args.image_root):
        print(f"Error: Image directory does not exist {args.image_root}")
        return

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # Read JSON file
    with open(args.json_path, 'r') as f:
        data = json.load(f)

    # Create image_id to image info mapping
    image_map = {img['id']: img for img in data['images']}

    # Get all category information
    categories = data.get('categories', [])
    num_categories = len(categories)

    # Create category to color mapping
    category_colors = {}
    for cat in categories:
        category_id = cat['id']
        category_colors[category_id] = get_color_by_category(category_id, num_categories)

    # Print category color mapping info
    if categories:
        print("\nCategory color mapping:")
        for cat in categories:
            cat_id = cat['id']
            cat_name = cat.get('name', f'category_{cat_id}')
            color = category_colors[cat_id]
            print(f"  Category {cat_id} ({cat_name}): RGB{color}")
        print()

    # Group annotations by image
    annotations_by_image = {}
    for ann in data['annotations']:
        image_id = ann['image_id']
        if image_id not in annotations_by_image:
            annotations_by_image[image_id] = []
        annotations_by_image[image_id].append(ann)

    print(f"\nFound {len(data['images'])} images")
    print(f"Found {len(data['annotations'])} annotations")

    # Get all image IDs
    all_image_ids = list(image_map.keys())

    # If max_images is set, randomly select images
    if args.max_images > 0 and len(all_image_ids) > args.max_images:
        import random
        selected_image_ids = random.sample(all_image_ids, args.max_images)
        print(f"\nRandomly selected {args.max_images} images for visualization")
    else:
        selected_image_ids = all_image_ids
        print(f"\nVisualizing all {len(selected_image_ids)} images")

    # Process each image
    processed_count = 0
    for image_id in selected_image_ids:
        image_info = image_map[image_id]
        file_name = image_info['file_name']
        width = image_info['width']
        height = image_info['height']

        # Load image
        image_path = os.path.join(args.image_root, file_name)
        if not os.path.exists(image_path):
            print(f"Warning: Image does not exist {image_path}")
            continue

        original_image = Image.open(image_path).convert('RGB')

        # Get annotations for this image
        annotations = annotations_by_image.get(image_id, [])

        print(f"\nProcessing image: {file_name}")
        print(f"  Size: {width} x {height}")
        print(f"  Annotation count: {len(annotations)}")

        # Draw bbox and mask for each annotation
        for ann in annotations:
            draw_bbox_and_mask(original_image, ann, category_colors)

        # Save visualization result
        output_path = os.path.join(args.output_dir, f"vis_{file_name}")
        original_image.save(output_path)
        print(f"  Saved to: {output_path}")

        processed_count += 1

    # Create combined visualization
    print("\n" + "=" * 60)
    print("Creating combined visualization...")

    # Get all visualized images
    vis_images = []
    for image_info in data['images']:
        image_id = image_info['id']
        # Only add images that were processed
        if image_id not in selected_image_ids:
            continue

        file_name = image_info['file_name']
        output_path = os.path.join(args.output_dir, f"vis_{file_name}")
        if os.path.exists(output_path):
            img = Image.open(output_path)
            vis_images.append(img)

    # Create grid layout
    if vis_images:
        # Assume images are similar in size, use first image dimensions as reference
        ref_width, ref_height = vis_images[0].size

        # Calculate grid dimensions
        cols = min(args.grid_cols, len(vis_images))
        rows = (len(vis_images) + cols - 1) // cols

        # Create combined image
        total_width = cols * ref_width
        total_height = rows * ref_height

        combined = Image.new('RGB', (total_width, total_height), (255, 255, 255))

        for i, img in enumerate(vis_images):
            row = i // cols
            col = i % cols
            combined.paste(img, (col * ref_width, row * ref_height))

        # Save combined visualization
        combined_path = os.path.join(args.output_dir, "combined_visualization.png")
        combined.save(combined_path)
        print(f"Combined visualization saved to: {combined_path}")
        print(f"Grid layout: {rows} rows x {cols} columns")
    else:
        print("Warning: No available visualization images to create combined visualization")

    print("\n" + "=" * 60)
    print(f"Visualization complete! Processed {processed_count} images")


if __name__ == "__main__":
    main()