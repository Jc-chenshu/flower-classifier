"""
步骤4: 构建CNN模型
运行: python step4_build_model.py
"""

import sys

sys.path.append('.')
from utils import (
    download_dataset, load_datasets, get_data_augmentation,
    load_class_names,
    IMG_HEIGHT, IMG_WIDTH
)
from tensorflow import keras
from tensorflow.keras import layers, models

print("=" * 50)
print("步骤4: 构建CNN模型")
print("=" * 50)

# 加载类别名称
class_names = load_class_names()
num_classes = len(class_names)
print(f"类别数量: {num_classes} ({class_names})")

# 构建模型
print("\n构建模型结构...")
model = models.Sequential([
    get_data_augmentation(),

    layers.Conv2D(16, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),

    layers.Dropout(0.2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(num_classes)
])

model.compile(
    optimizer='adam',
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# 打印结构
model.build(input_shape=(None, IMG_HEIGHT, IMG_WIDTH, 3))
model.summary()

# 保存模型结构
model.save('model_untrained.keras')
print("\n✓ 未训练模型已保存: model_untrained.keras")

print("\n步骤4完成！请运行 step5_train.py")