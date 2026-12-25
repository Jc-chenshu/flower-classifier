import matplotlib.pyplot as plt
import pickle

print("=" * 50)
print("步骤6: 训练结果分析")
print("=" * 50)

# 加载历史数据
try:
    with open('history.pkl', 'rb') as f:
        history = pickle.load(f)
except FileNotFoundError:
    print("错误: 未找到history.pkl，请先运行step5_train.py")
    exit(1)

acc = history['accuracy']
val_acc = history['val_accuracy']
loss = history['loss']
val_loss = history['val_loss']
epochs_range = range(len(acc))

# 绘图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(epochs_range, acc, 'b-o', label='训练准确率')
ax1.plot(epochs_range, val_acc, 'r-s', label='验证准确率')
ax1.set_title('准确率变化')
ax1.set_xlabel('Epochs')
ax1.set_ylabel('Accuracy')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(epochs_range, loss, 'b-o', label='训练损失')
ax2.plot(epochs_range, val_loss, 'r-s', label='验证损失')
ax2.set_title('损失变化')
ax2.set_xlabel('Epochs')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_curves.png')
plt.show()

print(f"\n最终训练准确率: {acc[-1]:.2%}")
print(f"最终验证准确率: {val_acc[-1]:.2%}")

# 判断是否过拟合
if val_acc[-1] < acc[-1] - 0.1:
    print("\n⚠ 警告: 可能出现过拟合（验证准确率明显低于训练准确率）")
else:
    print("\n✓ 模型泛化良好")

print("\n步骤6完成！请运行 step7_test.py")