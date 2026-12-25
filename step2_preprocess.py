import sys

sys.path.append('.')
from utils import download_dataset, load_datasets

print("=" * 50)
print("步骤2: 数据预处理")
print("=" * 50)

# 获取数据路径（如果步骤1已运行，会直接从缓存读取）
data_dir = download_dataset()

# 加载数据集
print("\n正在加载数据集...")
train_ds, val_ds = load_datasets(data_dir)

class_names = train_ds.class_names
print(f"\n✓ 数据集加载完成")
print(f"  类别: {class_names}")
print(f"  训练批次: {len(train_ds)}")
print(f"  验证批次: {len(val_ds)}")

# 保存类别名称供后续使用
import json

with open('class_names.json', 'w') as f:
    json.dump(class_names, f)
print("  类别名称已保存到 class_names.json")

print("\n步骤2完成！请运行 step3_visualize_data.py")