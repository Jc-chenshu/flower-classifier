import sys
sys.path.append('.')
from utils import load_class_names, IMG_HEIGHT, IMG_WIDTH
from tensorflow import keras
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

def predict_single_image(image_path, model, class_names):
    """
    对单张图片进行预测
    参数:
        image_path: 图片文件路径
        model: 加载好的模型
        class_names: 类别名称列表
    返回:
        predicted_class: 预测的类别名称
        confidence: 置信度（0-100%）
        all_scores: 所有类别的分数
    """
    # 1. 检查文件是否存在
    if not os.path.exists(image_path):
        print(f"[表情] 错误：找不到文件 {image_path}")
        return None, None, None

    # 2. 加载并预处理图片
    print(f"\n正在加载图片: {image_path}")
    img = Image.open(image_path).convert('RGB')

    # 显示原始图片信息
    print(f"原始尺寸: {img.size}")

    # 3. 调整尺寸（保持比例，然后裁剪或填充）
    img_resized = img.resize((IMG_WIDTH, IMG_HEIGHT))
    print(f"调整后尺寸: {img_resized.size}")

    # 4. 转换为数组并归一化（0-255 → 0-1）
    img_array = keras.preprocessing.image.img_to_array(img_resized)
    img_array = img_array / 255.0

    # 5. 增加批次维度（模型需要4维输入: batch, height, width, channels）
    img_batch = np.expand_dims(img_array, axis=0)
    print(f"输入模型形状: {img_batch.shape}")

    # 6. 模型预测
    print("正在预测...")
    predictions = model.predict(img_batch, verbose=0)

    # 7. 转换为概率（使用softmax）
    scores = tf.nn.softmax(predictions[0])

    # 8. 获取结果
    predicted_index = np.argmax(scores)
    predicted_class = class_names[predicted_index]
    confidence = 100 * np.max(scores)

    # 9. 显示所有类别的概率（教学用）
    print(f"\n{'='*40}")
    print("各类别预测概率:")
    print(f"{'='*40}")
    for i, class_name in enumerate(class_names):
        score_percent = 100 * scores[i]
        bar = "█" * int(score_percent / 5)  # 简单进度条
        marker = " ← 预测结果" if i == predicted_index else ""
        print(f"{class_name:12s}: {score_percent:6.2f}% {bar}{marker}")
    print(f"{'='*40}")

    return predicted_class, confidence, scores, img_resized


def visualize_prediction(original_img, predicted_class, confidence, class_names, scores):
    """
    可视化预测结果
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 左图：显示图片
    ax1.imshow(original_img)
    ax1.set_title(f"预测结果: {predicted_class}\n置信度: {confidence:.2f}%",
                  fontsize=14, color='green' if confidence > 70 else 'orange')
    ax1.axis('off')

    # 右图：显示概率柱状图
    colors = ['green' if i == np.argmax(scores) else 'gray' for i in range(len(class_names))]
    bars = ax2.barh(class_names, 100 * scores, color=colors)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel('置信度 (%)')
    ax2.set_title('各类别预测概率', fontsize=14)
    ax2.grid(axis='x', alpha=0.3)

    # 在柱状图上添加数值
    for i, (bar, score) in enumerate(zip(bars, scores)):
        width = bar.get_width()
        ax2.text(width + 1, bar.get_y() + bar.get_height()/2,
                f'{width:.1f}%', ha='left', va='center')

    plt.tight_layout()
    plt.savefig('single_prediction.png', dpi=150)
    plt.show()
    print("✓ 预测结果图已保存: single_prediction.png")


def main():
    print("=" * 50)
    print("步骤9: 单张图片实时预测")
    print("=" * 50)

    # 1. 加载训练好的模型
    try:
        model = keras.models.load_model('flower_classifier_model.keras')
        print("✓ 模型加载成功")
    except Exception as e:
        print(f"[表情] 错误：无法加载模型。请先运行step5_train.py训练模型")
        print(f"   详细错误: {e}")
        return

    # 2. 加载类别名称
    class_names = load_class_names()
    print(f"✓ 识别类别: {class_names}")

    # 3. 交互式输入图片路径
    print(f"\n{'='*50}")
    print("请输入图片路径（支持jpg/png格式）")
    print("示例: C:\\Users\\Desktop\\rose.jpg")
    print("输入 'quit' 退出程序")
    print(f"{'='*50}")

    while True:
        # 获取用户输入
        image_path = input("\n图片路径: ").strip()

        # 退出命令
        if image_path.lower() in ['quit', 'exit', 'q', '退出']:
            print("感谢使用，再见！")
            break

        # 去除引号（用户可能复制路径时带引号）
        image_path = image_path.strip('"').strip("'")

        # 预测
        result = predict_single_image(image_path, model, class_names)

        if result[0] is not None:
            predicted_class, confidence, scores, img_resized = result

            # 显示结果
            print(f"\n[表情] 最终预测: {predicted_class}")
            print(f"[表情] 置信度: {confidence:.2f}%")

            if confidence > 80:
                print("[表情] 模型非常确定！")
            elif confidence > 50:
                print("[表情]  模型比较确定，但可能有歧义")
            else:
                print("[表情] 模型不确定，建议换张清晰的图片")

            # 可视化
            visualize_prediction(img_resized, predicted_class, confidence,
                               class_names, scores)

            # 教学提示
            print(f"\n{'='*50}")
            print("教学提示：")
            print(f"1. 置信度>80%：模型很确定是{predicted_class}")
            print(f"2. 置信度50-80%：可能是{predicted_class}，但特征不明显")
            print(f"3. 置信度<50%：图片可能不属于训练的这5类花卉")
            print(f"{'='*50}")


# 预设测试图片（用于演示）
def demo_with_sample():
    """
    使用数据集中的图片进行演示（无需用户输入路径）
    """
    print("=" * 50)
    print("步骤9: 单张图片预测（自动演示模式）")
    print("=" * 50)

    # 加载模型和类别
    model = keras.models.load_model('flower_classifier_model.keras')
    class_names = load_class_names()
    print(f"✓ 识别类别: {class_names}")

    # 从数据集找一张测试图片
    data_dir = keras.utils.get_file(
        origin="https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz",
        fname='flower_photos',
        untar=True
    )
    import pathlib
    data_dir = pathlib.Path(data_dir)

    # 随机选一张（这里选roses类别第一张）
    sample_dir = data_dir / 'roses'
    sample_images = list(sample_dir.glob('*.jpg'))

    if len(sample_images) > 0:
        test_image = str(sample_images[0])
        print(f"\n演示图片: {test_image}")

        predicted_class, confidence, scores, img = predict_single_image(
            test_image, model, class_names
        )
        visualize_prediction(img, predicted_class, confidence, class_names, scores)

        print(f"\n实际类别: roses")
        print(f"预测类别: {predicted_class}")
        print(f"预测正确！[表情]" if predicted_class == 'roses' else "预测错误 [表情]")

    return test_image


if __name__ == "__main__":
    import sys

    # 检查是否有命令行参数
    if len(sys.argv) > 1:
        if sys.argv[1] == '--demo':
            # 演示模式：自动选一张测试
            demo_with_sample()
        else:
            # 直接预测指定路径
            image_path = sys.argv[1]
            model = keras.models.load_model('flower_classifier_model.keras')
            class_names = load_class_names()
            result = predict_single_image(image_path, model, class_names)
            if result[0]:
                visualize_prediction(result[3], result[0], result[1], class_names, result[2])
    else:
        # 交互模式
        main()
