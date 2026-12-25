# 花朵分类器 · Flower Classifier 🌸

基于 TensorFlow / Keras 的 CNN 图像分类项目：对 TensorFlow 官方花朵数据集（5 类：daisy 雏菊 / dandelion 蒲公英 / roses 玫瑰 / sunflowers 向日葵 / tulips 郁金香）做五分类。

代码按「步骤」拆成独立脚本，每一步都可以单独运行、单独观察结果，适合作为完整训练流程的学习示例。

## 流程

| 步骤 | 脚本 | 做了什么 |
|---|---|---|
| 1 | `step1_download.py` | 环境准备 + 下载数据集 `flower_photos.tgz` |
| 2 | `step2_preprocess.py` | 加载训练集 / 验证集（8:2，seed 123，180×180，batch 32） |
| 3 | `step3_visualize_data.py` | 可视化数据样本 → `data_samples.png` |
| 4 | `step4_build_model.py` | 构建 CNN 并保存未训练模型 `model_untrained.keras` |
| 5 | `step5_train.py` | 训练 15 轮，保存 `flower_classifier_model.keras` 与 `history.pkl` |
| 6 | `step6_analyze.py` | 分析训练曲线 → `training_curves.png` |
| 7 | `step7_test.py` | 加载模型做测试 / 预测可视化 → `test_results.png` |
| 8 | `step8_save.py` | 导出 TensorFlow SavedModel 到 `saved_model/flower_classifier` |
| 9 | `step9_predict_single.py` | 单张图片预测：`python step9_predict_single.py 图片路径`，输出类别、置信度与各类别得分图；`--demo` 可用示例图演示 |

`utils.py` 是各步骤共享的模块：全局配置（`IMG_HEIGHT/IMG_WIDTH=180`、`BATCH_SIZE=32`、`EPOCHS=15`）、数据增强层、数据集下载 / 加载、类别名称 JSON 读写。

## 模型结构

```text
Sequential(
  RandomFlip(horizontal) → RandomRotation(0.2) → RandomZoom(0.2)   # 数据增强
  Conv2D(16, 3) → MaxPool2D
  Conv2D(32, 3) → MaxPool2D
  Conv2D(64, 3) → MaxPool2D
  Dropout(0.2) → Flatten → Dense(128, relu) → Dense(5)
)
```

优化器 `adam`，损失 `SparseCategoricalCrossentropy(from_logits=True)`。

## 效果

![训练曲线](training_curves.png)
![测试结果](test_results.png)
![数据样例](data_samples.png)

## 运行

```bash
pip install -r requirements.txt
python step1_download.py            # 首次运行会下载数据集
python step2_preprocess.py
python step3_visualize_data.py
# ... 按步骤 4 → 9 依次运行
python step9_predict_single.py 你的图片.jpg
```

> 训练得到的模型文件（`*.keras`、`saved_model/`）体积较大（约 60MB+），未纳入版本库（见 `.gitignore`），按上述步骤运行即可生成。
