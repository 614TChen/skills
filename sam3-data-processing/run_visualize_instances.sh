#!/bin/bash
# SAM3 可视化结果启动脚本
# 使用方法: bash run_visualize_instances.sh --json_path <JSON路径> --image_root <图片目录> --output_dir <输出目录>

# 切换到脚本所在目录，确保相对路径正确
cd "$(dirname "$0")"

# 执行可视化脚本
python ./scripts/visualize_instances.py "$@"
