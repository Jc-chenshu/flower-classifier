"""
步骤5: 模型训练
运行: python step5_train.py
"""

import sys

sys.path.append('.')
from utils import (
    download_dataset, load_datasets, get_data_augmentation,
    load_class_names,
    IMG_HEIGHT, IMG_WIDTH, EPOCHS
)
from tensorflow import keras
from tensorflow.keras import layers, models
import pickle

print("=" * 50)
print("步骤5: 模型训练")
print("=" * 50)

# 加载类别名称
class_names = load_class_names()
num_classes = len(class_names)
print(f"类别: {class_names}")

# 加载数据
data_dir = download_dataset()
train_ds, val_ds, _ = load_datasets(data_dir)

# 构建模型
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

# 训练
print(f"\n开始训练（{EPOCHS}轮）...")
print("观察loss下降和accuracy上升\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    verbose=1
)

# 保存训练好的模型
model.save('flower_classifier_model.keras')
print("\n✓ 训练完成！模型已保存")

# 保存训练历史
with open('history.pkl', 'wb') as f:
    pickle.dump(history.history, f)
print("✓ 训练历史已保存: history.pkl")

print("\n步骤5完成！请运行 step6_analyze.py")