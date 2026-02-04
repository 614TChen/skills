---
name: sam3-data-processing
description: SAM3 批量图片分割和可视化工具。用于对图片进行文本提示的分割推理，生成 COCO 格式结果，并可视化检测框和掩膜。使用 sam3_data_processing 目录下的脚本进行批量推理和结果可视化。
---

# SAM3 数据处理

## 快速开始

处理图片的工作流程：

1. **批量推理**: 使用 `run_sam3_batch_inference.sh` 对图片进行分割
2. **结果可视化**: 使用 `run_visualize_instances.sh` 可视化检测结果

---

## 批量推理

### 命令行使用

```bash
# 基本用法
bash run_sam3_batch_inference.sh -i <输入路径> -p <文本提示>

# 输入为单张图片
bash run_sam3_batch_inference.sh -i /path/to/image.jpg -p "文本提示1"

# 输入为文件夹
bash run_sam3_batch_inference.sh -i /path/to/images/ -p "文本提示1,文本提示2,文本提示3"

# 自定义输出目录
bash run_sam3_batch_inference.sh -i /path/to/images/ -p "文本提示1" -o ./results

# 设置置信度阈值
bash run_sam3_batch_inference.sh -i /path/to/images/ -p "文本提示1" -t 0.3

# 设置分辨率
bash run_sam3_batch_inference.sh -i /path/to/images/ -p "文本提示1" --resolution 1008
```

### 参数说明

| 参数 | 简写 | 默认值 | 说明 |
|------|------|--------|------|
| `--input` / `-i` | 必填 | - | 输入路径，单张图片或文件夹 |
| `--prompt` / `-p` | 必填 | - | 文本提示词，支持多标签用逗号分隔 |
| `--output` / `-o` | 可选 | `./output` | 输出目录 |
| `--batch` / `-b` | 可选 | 1 | 批次大小 |
| `--resolution` | 可选 | 1008 | 输入分辨率 |
| `--threshold` / `-t` | 可选 | 0.5 | 置信度阈值 |

---

## 结果可视化

### 命令行使用

```bash
# 基本用法
bash run_visualize_instances.sh \
    --json_path ./output/instances_default.json \
    --image_root /path/to/images \
    --output_dir ./visualization_output

# 限制可视化图片数量（随机选择）
bash run_visualize_instances.sh \
    --json_path ./output/instances_default.json \
    --image_root /path/to/images \
    --output_dir ./viz \
    --max_images 5

# 设置网格列数
bash run_visualize_instances.sh \
    --json_path ./output/instances_default.json \
    --image_root /path/to/images \
    --output_dir ./viz \
    --grid_cols 3

# 设置随机种子（复现结果）
bash run_visualize_instances.sh \
    --json_path ./output/instances_default.json \
    --image_root /path/to/images \
    --output_dir ./viz \
    --random_seed 42
```

### 参数说明

| 参数 | 说明 |
|------|------|
| `--json_path` | COCO 格式的 JSON 文件路径 |
| `--image_root` | 图片根目录路径 |
| `--output_dir` | 可视化输出目录 |
| `--max_images` | 最多可视化图片数量，0 表示不限制 |
| `--grid_cols` | 综合展示图的列数 |
| `--random_seed` | 随机种子，用于复现结果 |

### 输出说明

可视化脚本会生成：
- `vis_{文件名}.jpg`: 每张图片的单独可视化结果
- `combined_visualization.png`: 所有结果的网格拼接图

---

## 完整工作流程

```bash
# 步骤 1: 批量推理
bash run_sam3_batch_inference.sh \
    -i /path/to/images/ \
    -p "person, car" \
    -o ./output

# 步骤 2: 可视化结果
bash run_visualize_instances.sh \
    --json_path ./output/instances_default.json \
    --image_root /path/to/images \
    --output_dir ./visualization_output \
    --max_images 10 \
    --grid_cols 2
```

---

## 注意事项

- 脚本路径相对于项目根目录
- 支持的图片格式: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tiff`, `.webp`
- 推理结果使用 RLE 格式存储分割掩膜
- 可视化结果颜色按类别 ID 自动分配

---
