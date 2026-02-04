"""
SAM3 Batch Image Segmentation Script
Supports single image or folder input inference, results saved in COCO format
"""
import os
from pathlib import Path
from typing import List, Union, Dict
from tqdm import tqdm
import argparse
import json
from datetime import datetime

import torch
from PIL import Image

from sam3 import build_sam3_image_model
from sam3.train.masks_ops import rle_encode

# Supported image extensions
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}


class SAM3BatchInference:
    """SAM3 Batch Inference Class"""

    def __init__(
        self,
        checkpoint_path: str,
        bpe_path: str,
        device: str = None,
        resolution: int = 1008,
        confidence_threshold: float = 0.5,
    ):
        self.checkpoint_path = checkpoint_path
        self.bpe_path = bpe_path
        self.resolution = resolution
        self.confidence_threshold = confidence_threshold

        # Set device
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # TensorFloat-32 optimization
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self._initialize_model()

    def _initialize_model(self):
        """Initialize SAM3 model"""
        print("Loading SAM3 model...")
        self.model = build_sam3_image_model(
            bpe_path=self.bpe_path,
            device=self.device,
            eval_mode=True,
            load_from_HF=False,
            checkpoint_path=self.checkpoint_path,
        )
        print("SAM3 model loaded successfully!")

        from sam3.model.sam3_image_processor import Sam3Processor
        self.processor = Sam3Processor(
            model=self.model,
            resolution=self.resolution,
            device=self.device,
            confidence_threshold=self.confidence_threshold,
        )

    def load_images(self, image_path: Union[str, Path]) -> List[Dict]:
        """Load images"""
        image_path = Path(image_path)
        images = []

        if image_path.is_file():
            if self._is_image(image_path):
                images.append(self._load_image(image_path))
        else:
            for ext in IMAGE_EXTENSIONS:
                for img_path in sorted(image_path.glob(f'*{ext}')):
                    images.append(self._load_image(img_path))
                for img_path in sorted(image_path.glob(f'*{ext.upper()}')):
                    if img_path not in [x['path'] for x in images]:
                        images.append(self._load_image(img_path))

        return images

    def _load_image(self, path: Path) -> Dict:
        """Load single image"""
        pil_image = Image.open(path)
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")
        return {
            'path': str(path),
            'image': pil_image,
            'name': path.stem,
            'width': pil_image.size[0],
            'height': pil_image.size[1],
        }

    def _is_image(self, path: Path) -> bool:
        return path.suffix.lower() in IMAGE_EXTENSIONS

    @staticmethod
    def is_single_image(path: Union[str, Path]) -> bool:
        """Check if input is a single image"""
        path = Path(path)
        return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS

    def inference(self, image_path: Union[str, Path], text_prompt: str,
                  batch_size: int = 1, output_dir: Union[str, Path] = "./output") -> str:
        """
        Run inference and save results in COCO format

        Supports multi-label input separated by commas, e.g., "person, car, dog"

        Optimization: Encode image features only once per image, reuse for multiple text prompts

        Args:
            image_path: Path to image or folder
            text_prompt: Text prompt(s) for segmentation
            batch_size: Number of images to process in a batch
            output_dir: Output directory for results

        Returns:
            COCO JSON file path
        """
        print(f"Loading image: {image_path}")
        images = self.load_images(image_path)
        print(f"Found {len(images)} images")

        self.processor.confidence_threshold = self.confidence_threshold

        # Parse multi-label input
        labels = [label.strip() for label in text_prompt.split(',') if label.strip()]
        print(f"Detection labels: {labels}")
        print(f"Batch size: {batch_size}")

        # Create categories
        categories = []
        for idx, label in enumerate(labels, start=1):
            categories.append({
                "id": idx,
                "name": label,
                "supercategory": label,
            })

        coco = {
            "info": {
                "description": "SAM3 Detection Results",
                "date_created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            },
            "images": [],
            "annotations": [],
            "categories": categories,
        }

        ann_id = 1

        # Batch processing: group images
        batch_count = (len(images) + batch_size - 1) // batch_size
        for batch_idx in range(batch_count):
            batch_start = batch_idx * batch_size
            batch_end = min((batch_idx + 1) * batch_size, len(images))
            batch_images = images[batch_start:batch_end]

            batch_pbar = tqdm(batch_images, desc=f"Batch {batch_idx + 1}/{batch_count}", leave=False)

            for img_info in batch_pbar:
                img_path = img_info['path']
                batch_pbar.set_postfix({'image': img_info['name']})

                # Ensure image info is added only once
                img_id = None
                for img in coco["images"]:
                    if img["file_name"] == os.path.basename(img_path):
                        img_id = img["id"]
                        break

                if img_id is None:
                    img_id = len(coco["images"]) + 1
                    coco["images"].append({
                        "id": img_id,
                        "file_name": os.path.basename(img_path),
                        "width": img_info['width'],
                        "height": img_info['height'],
                    })

                # Process image with text prompts
                try:
                    state = self.processor.set_image(img_info['image'])

                    # Clear previous text prompts
                    self.processor.reset_all_prompts(state)

                    # Iterate through all labels
                    for label in labels:
                        try:
                            state = self.processor.set_text_prompt(label, state)

                            boxes = state.get("boxes")
                            category_id = labels.index(label) + 1

                            if boxes is not None and boxes.shape[0] > 0:
                                self._add_annotation(coco, img_info, state, ann_id, img_id, category_id)
                                ann_id += boxes.shape[0]

                        except Exception as e:
                            import traceback
                            tqdm.write(f"  处理失败: {img_info['name']} ({label}) - {e}")

                except Exception as e:
                    import traceback
                    tqdm.write(f"  图片处理失败: {img_info['name']} - {e}")

            # Clear GPU memory after each batch
            torch.cuda.empty_cache() if self.device == "cuda" else None

        return self._save_coco(coco, output_dir, text_prompt)

    def _add_annotation(self, coco: Dict, img_info: Dict, state: Dict, start_id: int, img_id: int, category_id: int = 1):
        """Add annotation to COCO"""
        boxes = state["boxes"]
        masks = state.get("masks", [])
        scores = state["scores"]

        img_width = int(img_info['width'])
        img_height = int(img_info['height'])

        for i in range(len(boxes)):
            box = boxes[i].cpu().numpy()
            score = float(scores[i].cpu().numpy())

            x0, y0, x1, y1 = box

            # Boundary check: ensure bbox is within image boundaries
            x0 = max(0, min(img_width - 1, x0))
            y0 = max(0, min(img_height - 1, y0))
            x1 = max(0, min(img_width - 1, x1))
            y1 = max(0, min(img_height - 1, y1))

            # Ensure bbox is valid
            w = max(1, x1 - x0)
            h = max(1, y1 - y0)

            ann = {
                "id": start_id + i,
                "image_id": img_id,
                "category_id": category_id,
                "bbox": [float(x0), float(y0), float(w), float(h)],
                "area": float(w * h),
                "iscrowd": 0,
                "score": score,
            }

            if i < len(masks):
                # masks shape: (B, N, H, W) -> need (N, H, W) for rle_encode
                mask_tensor = masks[i].squeeze(0).cpu()  # shape: (H, W)
                rle = rle_encode(mask_tensor.unsqueeze(0))[0]
                ann["segmentation"] = {
                    "counts": rle["counts"],
                    "size": [img_info['height'], img_info['width']],
                }

                coco["annotations"].append(ann)

    def _save_coco(self, coco: Dict, output_dir: Union[str, Path], prompt: str) -> str:
        """Save COCO format results"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        coco_path = output_dir / "instances_default.json"
        with open(coco_path, 'w') as f:
            json.dump(coco, f, indent=2)

        self._print_summary(coco, prompt, coco_path)
        return str(coco_path)

    def _print_summary(self, coco: Dict, prompt: str, coco_path: str = None):
        """Print summary"""
        print(f"\n{'='*50}")
        print("SAM3 Batch Inference Results Summary")
        print(f"{'='*50}")
        print(f"Prompt: {prompt}")
        print(f"Number of categories: {len(coco['categories'])}")
        for cat in coco['categories']:
            count = len([ann for ann in coco['annotations'] if ann['category_id'] == cat['id']])
            print(f"  - {cat['name']}: {count} detections")
        print(f"Number of images: {len(coco['images'])}")
        print(f"Total detections: {len(coco['annotations'])}")
        print(f"{'='*50}")
        if coco_path:
            print(f"Results saved: {os.path.abspath(coco_path)}")
        else:
            print(f"Results saved: instances_default.json")


def main():
    parser = argparse.ArgumentParser(description="SAM3 Batch Image Segmentation")
    parser.add_argument('--input', '-i', type=str, required=True, help="Input path")
    parser.add_argument('--prompt', '-p', type=str, required=True, help="Text prompt, supports multiple labels separated by commas, e.g., 'person, car, dog'")
    parser.add_argument('--output', '-o', type=str, default='./output', help="Output directory")
    parser.add_argument('--batch', '-b', type=int, default=1, help="Batch size(not used temporarily)")
    parser.add_argument('--resolution', type=int, default=1008, help="Input resolution")
    parser.add_argument('--threshold', '-t', type=float, default=0.5, help="Confidence threshold")
    parser.add_argument('--device', type=str, default=None, help="Device")

    args = parser.parse_args()

    current_file_path = os.path.abspath(__file__)
    checkpoint_path = os.path.join(os.path.dirname(current_file_path), '..', 'models', 'sam3.pt')
    bpe_path = os.path.join(os.path.dirname(current_file_path), '..', 'models', 'bpe_simple_vocab_16e6.txt.gz')
    inferencer = SAM3BatchInference(
        checkpoint_path=checkpoint_path,
        bpe_path=bpe_path,
        device=args.device,
        resolution=args.resolution,
        confidence_threshold=args.threshold,
    )

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    coco_path = inferencer.inference(
        image_path=args.input,
        text_prompt=args.prompt,
        batch_size=args.batch,
        output_dir=args.output,
    )

    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
