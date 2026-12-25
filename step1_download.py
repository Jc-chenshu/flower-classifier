"""
步骤1: 环境准备与数据集下载
运行: python step1_download.py
"""

import sys
sys.path.append('.')
from utils import download_dataset
import tensorflow as tf

print("=" * 50)
print("步骤1: 下载数据集")
print("=" * 50)

print(f"TensorFlow版本: {tf.__version__}")

# 下载数据集
data_dir = download_dataset()
print(f"\n✓ 数据集下载完成")
print(f"  路径: {data_dir}")

# 查看结构
print("\n数据集内容:")
for item in sorted(data_dir.glob('*')):
    if item.is_dir():
        image_count = len(list(item.glob('*.jpg')))
        print(f"  {item.name}: {image_count}张")

print("\n步骤1完成！请运行 step2_preprocess.py")
