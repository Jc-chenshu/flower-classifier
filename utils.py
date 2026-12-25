"""
工具函数模块 - 各步骤共享的配置和函数
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import numpy as np
import pathlib
import json
import os

# ==================== 全局配置 ====================
IMG_HEIGHT = 180
IMG_WIDTH = 180
BATCH_SIZE = 32
EPOCHS = 15

# 类别名称缓存文件
CLASS_NAMES_FILE = 'class_names.json'

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ==================== 数据增强配置 ====================
def get_data_augmentation():
    """返回数据增强层"""
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.2),
    ])


# ==================== 保存/加载类别名称 ====================
def save_class_names(class_names):
    """保存类别名称到JSON文件"""
    with open(CLASS_NAMES_FILE, 'w', encoding='utf-8') as f:
        json.dump(class_names, f, ensure_ascii=False)
    print(f"✓ 类别名称已保存: {class_names}")


def load_class_names():
    """从JSON文件加载类别名称"""
    if not os.path.exists(CLASS_NAMES_FILE):
        raise FileNotFoundError(f"未找到{CLASS_NAMES_FILE}，请先运行数据加载步骤")
    with open(CLASS_NAMES_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)


# ==================== 数据集下载 ====================
def download_dataset():
    """下载并返回数据集路径"""
    dataset_url = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
    data_dir = tf.keras.utils.get_file(
        origin=dataset_url,
        fname='flower_photos',
        untar=True
    )
    return pathlib.Path(data_dir)


# ==================== 加载数据集（修复版）====================
def load_datasets(data_dir):
    """
    加载训练集和验证集
    返回: (train_ds, val_ds, class_names) - 注意返回class_names!
    """
    # 先加载原始数据集获取class_names（在map之前）
    train_ds_raw = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE
    )

    # 保存类别名称（在map之前保存，否则会丢失）
    class_names = train_ds_raw.class_names
    save_class_names(class_names)
    print(f"数据集类别: {class_names}")

    # 重新加载验证集
    val_ds_raw = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE
    )

    # 性能优化和标准化
    AUTOTUNE = tf.data.AUTOTUNE

    # 标准化层
    normalization_layer = layers.Rescaling(1. / 255)

    # 对训练集应用优化
    train_ds = train_ds_raw.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))

    # 对验证集应用优化
    val_ds = val_ds_raw.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

    return train_ds, val_ds, class_names