"""
SAM3 批量图片分割脚本
支持单张图片或文件夹输入的推理，结果以 COCO 格式保存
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

import sam3
from sam3 import build_sam3_image_model
from sam3.train.masks_ops import rle_encode

# 支持的图片格式
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}


class SAM3BatchInference:
    """SAM3 批量推理类"""

    def __init__(
        self,
        checkpoint_path: str = '/path/to/sam3.pt',
        device: str = None,
        resolution: int = 1008,
        confidence_threshold: float = 0.5,
    ):
        self.checkpoint_path = checkpoint_path
        self.resolution = resolution
        self.confidence_threshold = confidence_threshold

        # 设置设备
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用设备: {self.device}")

        # TensorFloat-32 优化
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # 获取 BPE 路径
        sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
        self.bpe_path = os.path.join(sam3_root, "assets", "bpe_simple_vocab_16e6.txt.gz")

        self._initialize_model()

    def _initialize_model(self):
        """初始化 SAM3 模型"""
        print("正在加载 SAM3 模型...")
        self.model = build_sam3_image_model(
            bpe_path=self.bpe_path,
            device=self.device,
            eval_mode=True,
            load_from_HF=False,
            checkpoint_path=self.checkpoint_path,
        )
        print("SAM3 模型加载完成！")

        from sam3.model.sam3_image_processor import Sam3Processor
        self.processor = Sam3Processor(
            model=self.model,
            resolution=self.resolution,
            device=self.device,
            confidence_threshold=self.confidence_threshold,
        )

    def load_images(self, image_path: Union[str, Path]) -> List[Dict]:
        """加载图片"""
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
        """加载单张图片"""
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
        """检查输入是否为单张图片"""
        path = Path(path)
        return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS

    def inference(self, image_path: Union[str, Path], text_prompt: str,
                  batch_size: int = 1, output_dir: Union[str, Path] = "./output") -> str:
        """
        执行推理并保存 COCO 格式结果

        支持多标签输入，用逗号分隔，例如："person, car, dog"

        Returns:
            COCO JSON 文件路径
        """
        print(f"正在加载图片: {image_path}")
        images = self.load_images(image_path)
        print(f"找到 {len(images)} 张图片")

        self.processor.confidence_threshold = self.confidence_threshold

        # 解析多标签输入
        labels = [label.strip() for label in text_prompt.split(',') if label.strip()]
        print(f"检测标签: {labels}")

        # 创建 categories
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
        # 记录已经添加图片信息的图片ID集合，避免重复
        added_images = set()

        for label in labels:
            label_pbar = tqdm(images, desc=f"检测 [{label}]")
            for img_info in label_pbar:
                try:
                    state = self.processor.set_image(img_info['image'])
                    state = self.processor.set_text_prompt(label, state)

                    boxes = state.get("boxes")
                    # 获取当前标签对应的 category_id
                    category_id = labels.index(label) + 1

                    # 确保图片信息只添加一次
                    img_key = img_info['path']
                    if img_key not in added_images:
                        img_id = len(coco["images"]) + 1
                        coco["images"].append({
                            "id": img_id,
                            "file_name": os.path.basename(img_info['path']),
                            "width": img_info['width'],
                            "height": img_info['height'],
                        })
                        added_images.add(img_key)
                    else:
                        # 获取已存在的图片ID
                        for img in coco["images"]:
                            if img["file_name"] == os.path.basename(img_info['path']):
                                img_id = img["id"]
                                break

                    if boxes is not None and boxes.shape[0] > 0:
                        self._add_annotation(coco, img_info, state, ann_id, img_id, category_id)
                        ann_id += boxes.shape[0]

                except Exception as e:
                    import traceback
                    label_pbar.write(f"  处理失败: {img_info['name']} - {e}")

        return self._save_coco(coco, output_dir, text_prompt)

    def _add_annotation(self, coco: Dict, img_info: Dict, state: Dict, start_id: int, img_id: int, category_id: int = 1):
        """添加标注到 COCO"""
        boxes = state["boxes"]
        masks = state.get("masks", [])
        scores = state["scores"]

        img_width = int(img_info['width'])
        img_height = int(img_info['height'])

        for i in range(len(boxes)):
            box = boxes[i].cpu().numpy()
            score = float(scores[i].cpu().numpy())

            x0, y0, x1, y1 = box

            # 边界检查：确保 bbox 在图片边界内
            x0 = max(0, min(img_width - 1, x0))
            y0 = max(0, min(img_height - 1, y0))
            x1 = max(0, min(img_width - 1, x1))
            y1 = max(0, min(img_height - 1, y1))

            # 确保 bbox 有效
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
                # masks shape: (B, N, H, W) -> 需要 (N, H, W) 给 rle_encode
                mask_tensor = masks[i].squeeze(0).cpu()  # shape: (H, W)
                rle = rle_encode(mask_tensor.unsqueeze(0))[0]
                ann["segmentation"] = {
                    "counts": rle["counts"],
                    "size": [img_info['height'], img_info['width']],
                }

                coco["annotations"].append(ann)

    def _save_coco(self, coco: Dict, output_dir: Union[str, Path], prompt: str) -> str:
        """保存 COCO 格式结果"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        coco_path = output_dir / "instances_default.json"
        with open(coco_path, 'w') as f:
            json.dump(coco, f, indent=2)

        self._print_summary(coco, prompt)
        return str(coco_path)

    def _print_summary(self, coco: Dict, prompt: str):
        """打印汇总"""
        print(f"\n{'='*50}")
        print("SAM3 批量推理结果汇总")
        print(f"{'='*50}")
        print(f"标签: {prompt}")
        print(f"类别数: {len(coco['categories'])}")
        for cat in coco['categories']:
            count = len([ann for ann in coco['annotations'] if ann['category_id'] == cat['id']])
            print(f"  - {cat['name']}: {count} 个检测")
        print(f"图片数: {len(coco['images'])}")
        print(f"检测总数: {len(coco['annotations'])}")
        print(f"{'='*50}")
        print(f"结果已保存: instances_default.json")


def main():
    parser = argparse.ArgumentParser(description="SAM3 批量图片分割")
    parser.add_argument('--input', '-i', type=str, required=True, help="输入路径")
    parser.add_argument('--prompt', '-p', type=str, required=True, help="文本提示词，支持多标签用逗号分隔，例如：'person, car, dog'")
    parser.add_argument('--output', '-o', type=str, default='./output', help="输出目录")
    parser.add_argument('--batch', '-b', type=int, default=1, help="批次大小")
    parser.add_argument('--resolution', type=int, default=1008, help="输入分辨率")
    parser.add_argument('--threshold', '-t', type=float, default=0.5, help="置信度阈值")
    parser.add_argument('--device', type=str, default=None, help="设备")

    args = parser.parse_args()

    inferencer = SAM3BatchInference(
        checkpoint_path='/path/to/sam3.pt',
        device=args.device,
        resolution=args.resolution,
        confidence_threshold=args.threshold,
    )

    coco_path = inferencer.inference(
        image_path=args.input,
        text_prompt=args.prompt,
        batch_size=args.batch,
        output_dir=args.output,
    )

    print(f"\n结果已保存到: {args.output}")


if __name__ == "__main__":
    main()
