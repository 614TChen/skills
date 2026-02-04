# SAM3 批量图片分割和可视化工具

基于 SAM3 模型，通过文本提示对图片进行批量分割，并可视化分割结果。

## 核心功能

- 批量分割推理：使用文本描述批量分割图片中的物体
- 结果可视化：将分割结果以检测框和掩膜形式显示出来
- 优化推理速度：通过共享编码结果显著提升处理效率

## 使用流程

### 第一步：批量推理

运行 `run_sam3_batch_inference.sh` 脚本：

```bash
bash run_sam3_batch_inference.sh -i 图片路径 -p "文本提示"
```

**参数说明：**

| 参数 | 说明 |
|------|------|
| `-i` | 输入图片路径（支持单张图片或整个文件夹） |
| `-p` | 文本提示（多个提示用逗号分隔，如 "人, 车, 树"） |
| `-o` | 输出目录（可选，默认为 `./output`） |
| `-t` | 置信度阈值（可选，默认为 0.5） |

**示例命令：**

```bash
bash run_sam3_batch_inference.sh -i ./images -p "people,car" -o ./output
```

### 第二步：可视化结果

运行 `run_visualize_instances.sh` 脚本：

```bash
bash run_visualize_instances.sh --json_path 结果.json --image_root 图片目录
```

**参数说明：**

| 参数 | 说明 |
|------|------|
| `--json_path` | 推理结果 JSON 文件路径 |
| `--image_root` | 原始图片目录 |
| `--max_images` | 可视化图片数量（可选） |
| 其他 | 布局和显示控制参数 |

**示例命令：**

```bash
bash run_visualize_instances.sh --json_path ./output/instances_default.json --max_images 5
```

## 输出文件

- **推理结果**：`instances_default.json`（标准 COCO 格式）
- **可视化图片**：
  - 每张原图的可视化结果
  - 所有结果的汇总网格图

## 性能优化

推理脚本通过共享 text prompt 和 image 的编码结果来优化推理速度。

**性能对比** (batch-size=1, num-prompts=2, num-images=37)：

| 版本 | 耗时 |
|------|------|
| 优化前 | 2m31.954s |
| 优化后 | 1m31.068s |

> 速度提升：约 40% 性能提升（包含模型加载时间）

## 文件结构

```
skills/sam3-data-processing/
├── models/
│   ├── bpe_simple_vocab_16e6.txt.gz
│   └── sam3.pt
├── scripts/
│   ├── sam3_batch_inference.old.py
│   ├── sam3_batch_inference.py
│   └── visualize_instances.py
└── README.md
```

## 模型文件下载

需要下载以下模型文件到 `models` 文件夹：

1. `sam3.pt` - SAM3 主模型
2. `bpe_simple_vocab_16e6.txt.gz` - 分词器词汇表

**下载地址：** [https://modelscope.cn/models/facebook/sam3](https://modelscope.cn/models/facebook/sam3)

## 安装依赖

参考： https://github.com/facebookresearch/sam3/tree/main

## 注意事项

- 脚本需在项目根目录执行
- 支持常见图片格式（如 JPG, PNG 等）
- 置信度阈值默认为 0.5，可通过 `-t` 参数调整
