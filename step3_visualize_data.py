"""
步骤3: 数据可视化
运行: python step3_visualize_data.py
"""

import sys

sys.path.append('.')
from utils import download_dataset, load_datasets, load_class_names, IMG_HEIGHT, IMG_WIDTH
import matplotlib.pyplot as plt

print("=" * 50)
print("步骤3: 数据可视化")
print("=" * 50)

# 加载数据
data_dir = download_dataset()
train_ds, val_ds, _ = load_datasets(data_dir)

# 从文件加载类别名称
class_names = load_class_names()

# 显示9张样本
plt.figure(figsize=(12, 8))
for images, labels in train_ds.take(1):
    for i in range(9):
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(images[i])
        plt.title(f"{class_names[labels[i]]}")
        plt.axis("off")

plt.suptitle("训练集样本", fontsize=16)
plt.tight_layout()
plt.savefig('data_samples.png')
plt.show()

print("✓ 可视化完成，图片保存为 data_samples.png")
print("\n步骤3完成！请运行 step4_build_model.py")