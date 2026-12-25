from tensorflow import keras
import json

print("=" * 50)
print("步骤8: 模型保存与导出")
print("=" * 50)

# 验证模型
model = keras.models.load_model('flower_classifier_model.keras')
print("✓ 模型文件: flower_classifier_model.keras")

with open('class_names.json', 'r') as f:
    class_names = json.load(f)
print(f"✓ 类别文件: class_names.json ({len(class_names)}个类别)")

# 导出为SavedModel格式（TensorFlow Serving用）
model.export('saved_model/flower_classifier')
print("✓ 导出SavedModel格式到: saved_model/flower_classifier/")

# 导出为TFLite（移动端用）
converter = keras.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open('flower_classifier.tflite', 'wb') as f:
    f.write(tflite_model)
print("✓ 导出TFLite格式: flower_classifier.tflite")

print("\n" + "=" * 50)
print("所有步骤完成！项目文件:")
print("  - flower_classifier_model.keras (Keras格式)")
print("  - flower_classifier.tflite (移动端格式)")
print("  - saved_model/ (TensorFlow Serving格式)")
print("=" * 50)