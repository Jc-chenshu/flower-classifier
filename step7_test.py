import sys

sys.path.append('.')
from utils import download_dataset, load_datasets, load_class_names, IMG_HEIGHT, IMG_WIDTH
from tensorflow import keras
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

print("=" * 50)
print("步骤7: 模型测试")
print("=" * 50)

# 加载模型
try:
    model = keras.models.load_model('flower_classifier_model.keras')
    print("✓ 模型加载成功")
except:
    print("错误: 未找到模型，请先运行step5_train.py")
    exit(1)

# 加载类别名称（从文件）
class_names = load_class_names()
print(f"类别: {class_names}")

# 加载数据
data_dir = download_dataset()
train_ds, val_ds, _ = load_datasets(data_dir)

# 测试验证集
test_images, test_labels = next(iter(val_ds.take(1)))

plt.figure(figsize=(15, 10))
correct = 0
total = 6

for i in range(total):
    img = test_images[i]
    img_batch = tf.expand_dims(img, 0)
    predictions = model.predict(img_batch, verbose=0)
    score = tf.nn.softmax(predictions[0])

    predicted = class_names[np.argmax(score)]
    actual = class_names[test_labels[i]]
    confidence = 100 * np.max(score)

    if predicted == actual:
        correct += 1

    ax = plt.subplot(2, 3, i + 1)
    plt.imshow(img)
    color = 'green' if predicted == actual else 'red'
    plt.title(f"预测: {predicted}\n实际: {actual}\n{confidence:.1f}%",
              color=color)
    plt.axis('off')

plt.suptitle(f"测试结果: {correct}/{total} 正确", fontsize=16)
plt.tight_layout()
plt.savefig('test_results.png')
plt.show()

print(f"\n测试准确率: {correct / total:.0%}")