# Day 3：数据增强与预处理

---

## 一、torchvision.transforms 概述

### 1.1 transforms 的设计理念

`transforms` 模块采用**可组合的函数式设计**，每个 transform 是一个可调用对象（实现 `__call__`），通过 `Compose` 串联：

```python
from torchvision import transforms

pipeline = transforms.Compose([
    transform_1,
    transform_2,
    transform_3,
    # ... 按顺序执行
])
```

### 1.2 数据流转换链

```
PIL Image (HWC, uint8, [0,255])
    ↓ Resize, RandomCrop 等 (PIL → PIL)
    ↓ ToTensor (PIL → Tensor, HWC→CHW, [0,255]→[0,1])
    ↓ Normalize (Tensor → Tensor, 标准化)
Tensor (CHW, float32, 标准化后)
```

---

## 二、PIL 级别的 Transform（输入为 PIL Image）

### 2.1 几何变换

```python
# Resize: 调整大小
transforms.Resize(256)                    # 短边缩放到 256
transforms.Resize((256, 256))             # 指定高宽

# RandomResizedCrop: 随机裁剪后缩放 (最常用的训练增强)
transforms.RandomResizedCrop(
    size=224,           # 输出尺寸
    scale=(0.08, 1.0),  # 裁剪面积比例范围
    ratio=(0.75, 1.33), # 裁剪宽高比范围
    interpolation=2,    # 插值方法: 0=最近邻, 1=双线性, 2=双三次
)

# CenterCrop: 中心裁剪
transforms.CenterCrop(224)

# RandomCrop: 随机位置裁剪
transforms.RandomCrop(224, padding=4)     # 先 padding 4 像素再裁剪

# RandomHorizontalFlip: 随机水平翻转
transforms.RandomHorizontalFlip(p=0.5)

# RandomVerticalFlip: 随机垂直翻转
transforms.RandomVerticalFlip(p=0.5)

# RandomRotation: 随机旋转
transforms.RandomRotation(degrees=15)     # 旋转 ±15 度

# RandomAffine: 随机仿射变换
transforms.RandomAffine(
    degrees=10,          # 旋转角度
    translate=(0.1, 0.1), # 平移比例
    scale=(0.9, 1.1),    # 缩放范围
    shear=5,             # 剪切角度
)

# RandomPerspective: 随机透视变换
transforms.RandomPerspective(distortion_scale=0.5, p=0.5)

# FiveCrop / TenCrop: 多裁剪
transforms.FiveCrop(224)   # 四角+中心，返回 5 张图
transforms.TenCrop(224)    # FiveCrop + 翻转，返回 10 张图
```

### 2.2 颜色变换

```python
# ColorJitter: 随机颜色抖动
transforms.ColorJitter(
    brightness=0.2,   # 亮度变化因子
    contrast=0.2,     # 对比度变化因子
    saturation=0.2,   # 饱和度变化因子
    hue=0.1,          # 色调变化因子 (0-0.5)
)

# RandomGrayscale: 随机灰度化
transforms.RandomGrayscale(p=0.1)

# RandomSolarize: 随机曝光反转
transforms.RandomSolarize(threshold=128, p=0.5)

# RandomPosterize: 随机减少颜色位数
transforms.RandomPosterize(bits=4, p=0.5)

# RandomEqualize: 随机直方图均衡化
transforms.RandomEqualize(p=0.5)

# RandomAutoContrast: 随机自动对比度
transforms.RandomAutoContrast(p=0.5)
```

### 2.3 组合增强策略

```python
# AutoAugment: 自动增强策略 (ImageNet 策略)
transforms.AutoAugment(transforms.AutoAugmentPolicy.IMAGENET)

# RandAugment: 随机增强策略
transforms.RandAugment(num_ops=2, magnitude=9)

# TrivialAugmentWide: 最简单的增强策略
transforms.TrivialAugmentWide()

# AugMix: 混合增强策略
transforms.AugMix(severity=3, mixture_width=3, chain_depth=-1)
```

---

## 三、Tensor 级别的 Transform（输入为 Tensor）

### 3.1 ToTensor

```python
transforms.ToTensor()
# 功能:
#   1. PIL Image / NumPy ndarray → Tensor
#   2. HWC → CHW (通道维度移到前面)
#   3. uint8 [0, 255] → float32 [0.0, 1.0]
#   4. 自动除以 255.0

# 注意: 如果输入已经是 Tensor，不做任何转换
```

### 3.2 Normalize

```python
transforms.Normalize(
    mean=[0.485, 0.456, 0.406],   # 各通道均值
    std=[0.229, 0.224, 0.225],     # 各通道标准差
)
# 计算: output = (input - mean) / std
# 注意: 必须在 ToTensor 之后使用 (输入是 [0,1] 范围的 Tensor)

# 常用数据集的 mean/std:
# ImageNet:  mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
# CIFAR-10:  mean=[0.491, 0.482, 0.447], std=[0.247, 0.243, 0.261]
# MNIST:     mean=[0.1307], std=[0.3081]  (单通道)
```

**为什么需要 Normalize？**

1. **加速收敛**：各通道数据分布相似，梯度下降更稳定
2. **数值稳定**：避免某些通道值过大导致梯度异常
3. **预训练模型要求**：预训练权重基于特定的归一化方式

### 3.3 RandomErasing

```python
transforms.RandomErasing(
    p=0.5,                  # 执行概率
    scale=(0.02, 0.33),     # 擦除面积比例范围
    ratio=(0.3, 3.3),       # 擦除区域宽高比范围
    value=0,                # 填充值: 0=黑色, 'random'=随机噪声
    inplace=False,
)
# 注意: 输入必须是 Tensor (在 ToTensor 之后使用)
```

### 3.4 ConvertImageDtype

```python
transforms.ConvertImageDtype(torch.float16)  # 转换 dtype
```

---

## 四、自定义 Transform

### 4.1 基本模式

```python
class CustomTransform:
    """自定义 Transform 模板"""
    def __init__(self, param1, param2):
        self.param1 = param1
        self.param2 = param2

    def __call__(self, img):
        # img 可能是 PIL Image 或 Tensor
        # 处理逻辑
        return processed_img

    def __repr__(self):
        return f'{self.__class__.__name__}(param1={self.param1})'
```

### 4.2 实用自定义 Transform 示例

```python
import torch
import random

class GaussianNoise:
    """添加高斯噪声 (Tensor 级别)"""
    def __init__(self, mean=0.0, std=0.1):
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        return tensor + torch.randn_like(tensor) * self.std + self.mean


class Cutout:
    """Cutout 数据增强: 随机遮挡一个方形区域"""
    def __init__(self, n_holes=1, length=16):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img):
        # img: Tensor (C, H, W)
        C, H, W = img.shape
        mask = torch.ones((H, W), dtype=torch.float32)

        for _ in range(self.n_holes):
            y = random.randint(0, H - self.length)
            x = random.randint(0, W - self.length)
            mask[y:y+self.length, x:x+self.length] = 0.0

        mask = mask.expand_as(img)
        return img * mask


class Mixup:
    """Mixup 数据增强 (需要修改训练循环)"""
    def __init__(self, alpha=0.2):
        self.alpha = alpha

    def __call__(self, img1, img2):
        lam = np.random.beta(self.alpha, self.alpha)
        return lam * img1 + (1 - lam) * img2


class RandomBlur:
    """随机高斯模糊 (PIL 级别)"""
    def __init__(self, p=0.5, kernel_size_range=(3, 7)):
        self.p = p
        self.kernel_size_range = kernel_size_range

    def __call__(self, img):
        if random.random() > self.p:
            return img
        from torchvision.transforms import functional as F
        kernel_size = random.choice(range(self.kernel_size_range[0],
                                          self.kernel_size_range[1] + 1, 2))
        return F.gaussian_blur(img, kernel_size)


class DeNormalize:
    """反归一化 (可视化用)"""
    def __init__(self, mean, std):
        self.mean = torch.tensor(mean).view(-1, 1, 1)
        self.std = torch.tensor(std).view(-1, 1, 1)

    def __call__(self, tensor):
        return tensor * self.std + self.mean
```

---

## 五、训练/验证的 Transform 差异

### 5.1 设计原则

| 原则 | 训练 | 验证/测试 |
|------|------|-----------|
| 随机性 | 需要随机增强 | 确定性操作 |
| 目的 | 增加数据多样性 | 统一评估标准 |
| 裁剪 | RandomResizedCrop | CenterCrop / Resize+CenterCrop |
| 翻转 | RandomHorizontalFlip | 不翻转 |
| 颜色 | ColorJitter 等 | 不做颜色增强 |

### 5.2 标准配置

```python
# ImageNet 标准配置
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.08, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.5),
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
```

### 5.3 轻量配置（快速实验）

```python
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
```

---

## 六、GPU 加速预处理 — DALI

### 6.1 为什么需要 DALI？

传统数据流水线的瓶颈：

```
CPU: 读取图像 → 解码 JPEG → Resize → Crop → Normalize → 传输到 GPU
                                                                    ↓
GPU:                                                          模型训练 (等待)
```

DALI 将预处理放到 GPU：

```
CPU: 读取图像文件 (不解码) → 传输到 GPU
                                    ↓
GPU: 解码 JPEG → Resize → Crop → Normalize → 模型训练 (流水线重叠)
```

### 6.2 DALI Pipeline 示例

```python
from nvidia.dali.pipeline import Pipeline
import nvidia.dali.types as types
import nvidia.dali.fn as fn

class SimplePipeline(Pipeline):
    def __init__(self, batch_size, num_threads, device_id, data_dir):
        super().__init__(batch_size, num_threads, device_id)
        self.input = fn.readers.file(file_root=data_dir)
        self.decode = fn.decoders.image(device="mixed")  # GPU 解码
        self.resize = fn.resize(device="gpu", resize_x=224, resize_y=224)
        self.normalize = fn.normalize(device="gpu", mean=[0.485*255, 0.456*255, 0.406*255],
                                       stddev=[0.229*255, 0.224*255, 0.225*255])

    def define_graph(self):
        jpegs, labels = self.input
        images = self.decode(jpegs)
        images = self.resize(images)
        images = self.normalize(images)
        return images, labels
```

---

## 七、不均衡数据处理

### 7.1 类别不均衡的类型

| 类型 | 示例 | 处理策略 |
|------|------|----------|
| 轻度不均衡 (1:5) | 猫狗分类 | WeightedRandomSampler |
| 中度不均衡 (1:50) | 缺陷检测 | Focal Loss + 重采样 |
| 极端不均衡 (1:1000) | 异常检测 | 异常检测算法 + 过采样 |

### 7.2 WeightedRandomSampler 详解

```python
from torch.utils.data import WeightedRandomSampler
import numpy as np

# Step 1: 统计各类别数量
labels = np.array([0]*8000 + [1]*1000 + [2]*500)
class_counts = np.bincount(labels)  # [8000, 1000, 500]

# Step 2: 计算类别权重 (逆频率)
class_weights = 1.0 / class_counts  # [0.000125, 0.001, 0.002]

# Step 3: 为每个样本分配权重
sample_weights = class_weights[labels]

# Step 4: 创建采样器
sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(labels),
    replacement=True,  # 必须为 True (少数类需要重复采样)
)

# 效果: 采样后各类别数量大致相等
```

### 7.3 其他处理方法

```python
# 方法1: 过采样 (Oversampling) — 复制少数类
from imblearn.over_sampling import RandomOverSampler
ros = RandomOverSampler()
X_resampled, y_resampled = ros.fit_resample(X, y)

# 方法2: 欠采样 (Undersampling) — 减少多数类
from imblearn.under_sampling import RandomUnderSampler
rus = RandomUnderSampler()
X_resampled, y_resampled = rus.fit_resample(X, y)

# 方法3: SMOTE — 合成少数类样本
from imblearn.over_sampling import SMOTE
smote = SMOTE()
X_resampled, y_resampled = smote.fit_resample(X, y)

# 方法4: Focal Loss — 降低易分样本权重
# (详见 Day 5)

# 方法5: 类别权重 — 在损失函数中加权
class_weights = torch.tensor([1.0, 8.0, 16.0])  # 少数类权重高
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

---

## 八、torchvision.transforms.functional

### 8.1 函数式 API

`functional` 模块提供了**不带随机性的函数式 API**，适合需要精确控制的场景：

```python
from torchvision.transforms import functional as F

# 裁剪
img = F.crop(img, top=10, left=10, height=224, width=224)

# 中心裁剪
img = F.center_crop(img, output_size=224)

# 缩放
img = F.resize(img, size=256)

# 翻转
img = F.hflip(img)
img = F.vflip(img)

# 旋转
img = F.rotate(img, angle=15)

# 调整亮度/对比度/饱和度/色调
img = F.adjust_brightness(img, brightness_factor=1.2)
img = F.adjust_contrast(img, contrast_factor=1.5)
img = F.adjust_saturation(img, saturation_factor=0.8)
img = F.adjust_hue(img, hue_factor=0.1)

# 归一化
img = F.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

# 转换
tensor = F.to_tensor(pil_image)
pil_image = F.to_pil_image(tensor)
```

---

## 九、源码阅读指引

### torch/utils/data/sampler.py

| 类 | 关注点 |
|----|--------|
| `Sampler` | 抽象基类，`__iter__` 和 `__len__` |
| `RandomSampler` | `replacement` 和 `num_samples` 参数 |
| `WeightedRandomSampler` | `weights` 如何影响采样概率 |

### torchvision/transforms/

| 文件 | 关注点 |
|------|--------|
| `transforms.py` | 各 Transform 类的实现 |
| `functional.py` | 底层函数实现 |
| `autoaugment.py` | AutoAugment 策略 |

---

## 本日关键词

`transforms`, `Compose`, `ToTensor`, `Normalize`, `RandomResizedCrop`, `RandomHorizontalFlip`, `ColorJitter`, `RandomErasing`, `AutoAugment`, `RandAugment`, `GaussianNoise`, `Cutout`, `Mixup`, `WeightedRandomSampler`, `DALI`, `functional`, `FocalLoss`, `class_weight`, `Oversampling`, `SMOTE`
