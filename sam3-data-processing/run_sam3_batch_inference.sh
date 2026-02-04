#!/bin/bash
# SAM3 批量图片分割启动脚本
# 使用方法: bash run_sam3_batch_inference.sh -i <输入路径> -p <文本提示> [其他参数]

# 切换到脚本所在目录，确保相对路径正确
cd "$(dirname "$0")"

# 执行推理脚本
python ./scripts/sam3_batch_inference.py "$@"
