# Day 4：模型压缩 — 量化

---

## 一、量化基本概念

### 1.1 什么是量化

将模型参数从高精度 (FP32) 转换为低精度 (INT8/INT4)，减少存储和计算开销：

```
FP32: 1.2345678 → 4 字节
INT8: 1.2345678 → 量化为整数 127 → 1 字节 (4x 压缩)
```

### 1.2 量化的数学表示

```
量化: q = round(x / scale + zero_point)
反量化: x = (q - zero_point) * scale

其中:
  scale = (max - min) / (qmax - qmin)
  zero_point = round(qmin - min / scale)
  qmin/qmax: 量化范围 (INT8: [-128, 127] 或 [0, 255])
```

### 1.3 对称量化 vs 非对称量化

| 特性 | 对称量化 | 非对称量化 |
|------|----------|-----------|
| zero_point | 0 | 非零 |
| 量化范围 | [-max, max] | [min, max] |
| 精度 | 较低 | 较高 |
| 计算效率 | 更高 (零点为0) | 较低 |
| 适用 | 权重 (近似对称) | 激活值 (ReLU 后非负) |

```python
# 对称量化
# scale = max(abs(x)) / 127
# q = round(x / scale)
# x_hat = q * scale

# 非对称量化
# scale = (max(x) - min(x)) / 255
# zero_point = round(-min(x) / scale)
# q = round(x / scale + zero_point)
# x_hat = (q - zero_point) * scale
```

### 1.4 per-tensor vs per-channel

| 粒度 | 说明 | 精度 | 效率 |
|------|------|------|------|
| per-tensor | 整个 Tensor 用一组 scale/zp | 低 | 高 |
| per-channel | 每个 channel 独立 scale/zp | 高 | 略低 |

---

## 二、PyTorch 量化方式

### 2.1 三种量化方式对比

| 方式 | 精度损失 | 实现难度 | 需要数据 | 适用场景 |
|------|---------|---------|---------|---------|
| 动态量化 | 最小 | 最简单 | 否 | NLP、RNN |
| 静态量化 | 中等 | 中等 | 是 (校准) | CNN 推理 |
| QAT | 最小 | 最复杂 | 是 (训练) | 精度敏感场景 |

### 2.2 动态量化

```python
import torch.quantization as quant

# 动态量化: 推理时动态量化权重，激活值保持 FP32
model_dynamic = quant.quantize_dynamic(
    model,
    {nn.Linear},      # 只量化 Linear 层
    dtype=torch.qint8,
)

# 特点:
# - 不需要校准数据
# - 权重预先量化为 INT8
# - 激活值在推理时动态量化
# - 精度损失最小
# - 适合 NLP 模型 (BERT, GPT)
```

### 2.3 静态量化

```python
# Step 1: 准备模型
model.eval()
model.qconfig = quant.get_default_qconfig('fbgemm')  # x86 CPU
# model.qconfig = quant.get_default_qconfig('qnnpack')  # ARM CPU

# Step 2: 融合模块 (Conv+BN+ReLU → ConvBNReLU)
quant.fuse_modules(model, [['conv', 'bn', 'relu']], inplace=True)

# Step 3: 插入观察者 (Observer)
quant.prepare(model, inplace=True)

# Step 4: 校准 (用代表数据跑几个 batch)
with torch.no_grad():
    for data, _ in calib_loader:
        model(data)

# Step 5: 转换为量化模型
quant.convert(model, inplace=True)

# Step 6: 推理
output = model(test_data)
```

### 2.4 量化感知训练 (QAT)

```python
# Step 1: 准备模型
model.train()
model.qconfig = quant.get_default_qat_qconfig('fbgemm')

# Step 2: 融合模块
quant.fuse_modules(model, [['conv', 'bn', 'relu']], inplace=True)

# Step 3: 插入假量化节点
quant.prepare_qat(model, inplace=True)

# Step 4: 正常训练 (假量化节点模拟量化误差)
for epoch in range(num_epochs):
    for data, target in train_loader:
        output = model(data)
        loss = criterion(output, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# Step 5: 转换为量化模型
model.eval()
quant.convert(model, inplace=True)
```

---

## 三、fuse_modules 详解

### 3.1 为什么需要融合

```
未融合:
  Conv → BN → ReLU
  3 次内存读写

融合后:
  ConvBNReLU
  1 次内存读写

数学等价:
  Conv: y = W*x + b
  BN:   z = (y - mean) / sqrt(var + eps) * gamma + beta
       = (W*x + b - mean) / sqrt(var + eps) * gamma + beta
       = W'*x + b'  ← 可以合并为一个新的 Conv
  ReLU: r = max(0, z)  ← 可以合并到 Conv 的激活
```

### 3.2 融合规则

```python
# 常见融合组合:
# Conv2d + BatchNorm2d + ReLU → ConvBnReLU2d
# Conv2d + BatchNorm2d → ConvBn2d
# Linear + ReLU → LinearReLU

# 手动融合
quant.fuse_modules(model, [
    ['features.0', 'features.1', 'features.2'],  # Conv+BN+ReLU
    ['features.3', 'features.4'],                  # Conv+BN
], inplace=True)

# 自动融合 (PyTorch 1.8+)
from torch.quantization import fuse_modules
model = torch.ao.quantization.fuse_modules(model, [['conv', 'bn', 'relu']])
```

---

## 四、Observer 详解

### 4.1 Observer 的作用

Observer 在校准阶段收集激活值的统计信息 (min, max)，用于计算量化参数 (scale, zero_point)：

```python
# 常用 Observer:
# MinMaxObserver: 记录全局 min/max
# MovingAverageMinMaxObserver: 指数移动平均 min/max
# HistogramObserver: 直方图统计，更精确
# LearnedGridObserver: 可学习的量化参数 (QAT)
```

### 4.2 校准数据量

```python
# 校准数据量建议:
# - 最少: 1-2 个 batch
# - 推荐: 5-10 个 batch (约 128-1024 个样本)
# - 精确: 50-100 个 batch

# 校准数据应具有代表性:
# - 覆盖各种输入分布
# - 不要用异常数据
# - 与实际推理数据分布一致
```

---

## 五、量化精度评估

### 5.1 量化前后对比

```python
def compare_quant_accuracy(model_fp32, model_quant, test_loader):
    model_fp32.eval()
    model_quant.eval()

    correct_fp32 = 0
    correct_quant = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            output_fp32 = model_fp32(data)
            output_quant = model_quant(data)

            pred_fp32 = output_fp32.argmax(dim=1)
            pred_quant = output_quant.argmax(dim=1)

            correct_fp32 += (pred_fp32 == target).sum().item()
            correct_quant += (pred_quant == target).sum().item()
            total += target.size(0)

    acc_fp32 = 100 * correct_fp32 / total
    acc_quant = 100 * correct_quant / total
    print(f'FP32: {acc_fp32:.2f}%, Quantized: {acc_quant:.2f}%, Drop: {acc_fp32 - acc_quant:.2f}%')
```

### 5.2 精度损失可接受范围

| 任务 | 可接受精度损失 |
|------|---------------|
| 分类 (Top-1) | < 1% |
| 检测 (mAP) | < 2% |
| 分割 (mIoU) | < 2% |
| NLP (F1) | < 1% |

---

## 六、量化部署后端

| 后端 | 适用平台 | qconfig |
|------|----------|---------|
| fbgemm | x86 CPU (服务器) | `get_default_qconfig('fbgemm')` |
| qnnpack | ARM CPU (移动端) | `get_default_qconfig('qnnpack')` |
| TensorRT | NVIDIA GPU | 通过 ONNX 转换 |
| ONNX Runtime | 通用 | 通过 ONNX 转换 |

---

## 七、源码阅读指引

### torch/quantization/

| 文件 | 关注点 |
|------|--------|
| `quantize.py` | `quantize_dynamic`, `prepare`, `convert` |
| `observer.py` | 各 Observer 的实现 |
| `fake_quantize.py` | 假量化节点 (QAT) |
| `fuse_modules.py` | 模块融合逻辑 |
| `qconfig.py` | QConfig 配置 |

---

## 本日关键词

`量化`, `INT8`, `对称量化`, `非对称量化`, `per-tensor`, `per-channel`, `scale`, `zero_point`, `动态量化`, `静态量化`, `QAT`, `Observer`, `fuse_modules`, `校准`, `fbgemm`, `qnnpack`, `FakeQuantize`
