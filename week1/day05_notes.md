# Day 5：损失函数与度量

---

## 一、损失函数总览

### 1.1 损失函数的作用

损失函数衡量模型预测与真实标签之间的差距，是训练优化的目标：

```
训练目标: min_θ L(f_θ(x), y)
```

### 1.2 PyTorch 损失函数分类

| 类别 | 损失函数 | 适用任务 |
|------|----------|----------|
| 回归 | MSELoss, L1Loss, SmoothL1Loss, HuberLoss | 数值预测 |
| 二分类 | BCELoss, BCEWithLogitsLoss, SoftMarginLoss | 二分类 |
| 多分类 | CrossEntropyLoss, NLLLoss, MultiMarginLoss | 多分类 |
| 排序 | MarginRankingLoss, TripletMarginLoss | 度量学习 |
| 分布匹配 | KLDivLoss, MMD | 知识蒸馏/域适应 |
| 目标检测 | FocalLoss, GIoULoss, DIoULoss | 检测/分割 |

---

## 二、CrossEntropyLoss 深度解析

### 2.1 数学定义

```
CrossEntropyLoss(x, y) = -log(softmax(x)[y])
                       = -x[y] + log(∑_j exp(x[j]))

等价于: LogSoftmax + NLLLoss
```

### 2.2 使用方式

```python
import torch
import torch.nn as nn

criterion = nn.CrossEntropyLoss()

# 输入: (N, C) 未归一化的 logits (不需要手动 softmax!)
# 目标: (N,) 类别索引 (不需要 one-hot!)
logits = torch.randn(3, 5)        # 3个样本, 5个类别
labels = torch.tensor([0, 2, 1])  # 类别索引
loss = criterion(logits, labels)

# 带类别权重
class_weights = torch.tensor([1.0, 2.0, 2.0, 1.0, 1.0])  # 少数类权重高
criterion = nn.CrossEntropyLoss(weight=class_weights)

# 带标签平滑
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
# 标签平滑: y_k = (1 - smoothing) * y_k + smoothing / C
# 效果: 防止模型过于自信，提高泛化能力
```

### 2.3 数值稳定性：LogSumExp 技巧

```python
# ❌ 朴素实现 (数值不稳定)
def naive_cross_entropy(logits, labels):
    log_softmax = logits - torch.log(torch.exp(logits).sum(dim=1, keepdim=True))
    return -log_softmax[range(len(labels)), labels].mean()
# 问题: exp(large_number) → inf → log(inf) → nan

# ✅ LogSumExp 技巧 (PyTorch 内部实现)
def stable_log_softmax(logits):
    max_logits = logits.max(dim=1, keepdim=True)[0]  # 减去最大值
    log_sum_exp = max_logits + torch.log(torch.exp(logits - max_logits).sum(dim=1, keepdim=True))
    return logits - log_sum_exp

# 原理:
# log(∑ exp(x_i)) = max(x) + log(∑ exp(x_i - max(x)))
# 其中 x_i - max(x) ≤ 0，所以 exp 不会溢出
```

### 2.4 label_smoothing 详解

```python
# 标准 one-hot: [0, 0, 1, 0, 0]
# label_smoothing=0.1:
#   y_smooth = (1 - 0.1) * [0, 0, 1, 0, 0] + 0.1 / 5 * [1, 1, 1, 1, 1]
#            = [0.02, 0.02, 0.92, 0.02, 0.02]

# 效果:
# 1. 防止模型输出极端值 (logits 过大)
# 2. 相当于正则化，提高泛化能力
# 3. 典型值: 0.05 ~ 0.2

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
```

---

## 三、BCEWithLogitsLoss 深度解析

### 3.1 数学定义

```
BCEWithLogitsLoss(x, y) = -[y * log(σ(x)) + (1-y) * log(1-σ(x))]

其中 σ(x) = sigmoid(x)
等价于: Sigmoid + BCELoss
```

### 3.2 使用方式

```python
# 多标签二分类 (每个类别独立判断)
criterion = nn.BCEWithLogitsLoss()

logits = torch.randn(4, 3)           # 4个样本, 3个独立标签
targets = torch.tensor([
    [1., 0., 1.],
    [0., 1., 0.],
    [1., 1., 0.],
    [0., 0., 1.],
])
loss = criterion(logits, targets)

# 单标签二分类
logits = torch.randn(4)              # 4个样本
targets = torch.tensor([1., 0., 1., 0.])
loss = criterion(logits, targets)

# 带 pos_weight (正样本权重)
pos_weight = torch.tensor([5.0])     # 正样本权重是负样本的5倍
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
# loss = -[pos_weight * y * log(σ(x)) + (1-y) * log(1-σ(x))]
```

### 3.3 数值稳定性

```python
# ❌ 分开计算 (不稳定)
sigmoid_output = torch.sigmoid(logits)  # 可能接近 0 或 1
loss = -(targets * torch.log(sigmoid_output) + (1-targets) * torch.log(1-sigmoid_output))
# 当 sigmoid_output ≈ 0 时: log(0) → -inf
# 当 sigmoid_output ≈ 1 时: log(1-1) → -inf

# ✅ BCEWithLogitsLoss 合并计算 (稳定)
# 内部使用: max(x, 0) - x*y + log(1 + exp(-|x|))
# 避免 log(sigmoid) 的数值问题
```

---

## 四、其他常用损失函数

### 4.1 回归损失

```python
# MSELoss (L2 Loss): 均方误差
criterion = nn.MSELoss()
loss = criterion(predicted, target)  # mean((predicted - target)²)

# L1Loss: 平均绝对误差
criterion = nn.L1Loss()
loss = criterion(predicted, target)  # mean(|predicted - target|)

# SmoothL1Loss (Huber Loss): L1 和 L2 的结合
criterion = nn.SmoothL1Loss(beta=1.0)
# |x| < beta: 0.5 * x² / beta
# |x| >= beta: |x| - 0.5 * beta
# 优势: 对异常值不敏感 (比 L2)，在零点附近可导 (比 L1)

# HuberLoss (同 SmoothL1Loss，PyTorch 1.9+)
criterion = nn.HuberLoss(delta=1.0)
```

### 4.2 NLLLoss (负对数似然)

```python
# NLLLoss: 需要手动 log_softmax
criterion = nn.NLLLoss()
log_probs = torch.log_softmax(logits, dim=1)  # 手动 log_softmax
loss = criterion(log_probs, labels)

# CrossEntropyLoss = LogSoftmax + NLLLoss
# 一般直接用 CrossEntropyLoss 即可
```

### 4.3 KL 散度损失

```python
# KLDivLoss: 知识蒸馏常用
criterion = nn.KLDivLoss(reduction='batchmean')
# loss = sum(target * (log(target) - log_pred))
# 注意: input 需要是 log 概率 (先 log_softmax)

student_log_probs = torch.log_softmax(student_logits, dim=1)
teacher_probs = torch.softmax(teacher_logits / T, dim=1)  # T 是温度
loss = criterion(student_log_probs, teacher_probs)
```

### 4.4 TripletMarginLoss (度量学习)

```python
# Triplet Loss: 拉近锚点与正样本，推远锚点与负样本
criterion = nn.TripletMarginLoss(margin=1.0, p=2)
# loss = max(0, ||anchor - positive||² - ||anchor - negative||² + margin)

anchor = torch.randn(4, 128)
positive = torch.randn(4, 128)  # 与 anchor 同类
negative = torch.randn(4, 128)  # 与 anchor 不同类
loss = criterion(anchor, positive, negative)
```

---

## 五、自定义损失函数

### 5.1 基本模式

```python
class CustomLoss(nn.Module):
    def __init__(self, param1, param2):
        super().__init__()
        self.param1 = param1
        self.param2 = param2

    def forward(self, predicted, target):
        # 计算损失
        loss = ...
        return loss
```

### 5.2 Focal Loss 详解

```python
class FocalLoss(nn.Module):
    """
    Focal Loss: 解决类别不均衡问题
    论文: "Focal Loss for Dense Object Detection"

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    alpha: 正负样本权重 (默认 0.25)
    gamma: 聚焦参数 (默认 2.0)
      gamma=0 → 等价于标准交叉熵
      gamma越大 → 越关注难分样本
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction='none'
        )
        pt = torch.exp(-bce)  # pt = p_t，正确类别的概率
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss
```

**Focal Loss 的直觉理解**：

```
易分样本 (p_t 接近 1):
  (1 - p_t)^gamma ≈ 0 → loss 被大幅缩小
  例: p_t=0.9, gamma=2 → (1-0.9)² = 0.01 → loss 缩小 100 倍

难分样本 (p_t 接近 0):
  (1 - p_t)^gamma ≈ 1 → loss 几乎不变
  例: p_t=0.1, gamma=2 → (1-0.1)² = 0.81 → loss 缩小 1.2 倍

效果: 模型更关注难分样本，减少易分样本的干扰
```

### 5.3 Dice Loss (分割任务)

```python
class DiceLoss(nn.Module):
    """Dice Loss: 处理类别不均衡的分割任务"""
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, predicted, target):
        predicted = torch.sigmoid(predicted)
        predicted = predicted.view(-1)
        target = target.view(-1)

        intersection = (predicted * target).sum()
        dice = (2.0 * intersection + self.smooth) / (
            predicted.sum() + target.sum() + self.smooth
        )
        return 1.0 - dice
```

### 5.4 Label Smoothing Cross Entropy

```python
class LabelSmoothingCE(nn.Module):
    """手动实现标签平滑交叉熵"""
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits, targets):
        n_classes = logits.size(-1)
        log_probs = torch.log_softmax(logits, dim=-1)

        # 构建平滑标签
        with torch.no_grad():
            smooth_targets = torch.zeros_like(log_probs)
            smooth_targets.fill_(self.smoothing / (n_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)

        loss = (-smooth_targets * log_probs).sum(dim=-1).mean()
        return loss
```

---

## 六、评估指标 (Metrics)

### 6.1 分类指标

```python
# 准确率 (Accuracy)
def accuracy(output, target):
    pred = output.argmax(dim=1)
    return (pred == target).float().mean()

# Top-K 准确率
def topk_accuracy(output, target, k=5):
    _, topk = output.topk(k, dim=1)
    correct = topk.eq(target.unsqueeze(1)).any(dim=1)
    return correct.float().mean()

# 精确率 / 召回率 / F1 (二分类)
from sklearn.metrics import precision_score, recall_score, f1_score

preds = output.argmax(dim=1).cpu().numpy()
labels = target.cpu().numpy()
precision = precision_score(labels, preds, average='macro')
recall = recall_score(labels, preds, average='macro')
f1 = f1_score(labels, preds, average='macro')

# 混淆矩阵
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(labels, preds)

# AUC-ROC
from sklearn.metrics import roc_auc_score
probs = torch.softmax(output, dim=1)[:, 1].cpu().numpy()
auc = roc_auc_score(labels, probs)
```

### 6.2 回归指标

```python
# MSE / RMSE
mse = ((predicted - target) ** 2).mean()
rmse = mse.sqrt()

# MAE
mae = (predicted - target).abs().mean()

# R² Score
ss_res = ((target - predicted) ** 2).sum()
ss_tot = ((target - target.mean()) ** 2).sum()
r2 = 1 - ss_res / ss_tot
```

### 6.3 使用 torchmetrics 库

```python
# 推荐使用 torchmetrics (PyTorch Lightning 团队维护)
from torchmetrics import Accuracy, F1Score, AUROC

accuracy = Accuracy(task='multiclass', num_classes=10).to('cuda')
f1 = F1Score(task='multiclass', num_classes=10, average='macro').to('cuda')

for data, target in val_loader:
    output = model(data.to('cuda'))
    preds = output.argmax(dim=1)

    accuracy.update(preds, target.to('cuda'))
    f1.update(preds, target.to('cuda'))

print(f'Accuracy: {accuracy.compute():.4f}')
print(f'F1: {f1.compute():.4f}')

# 重置
accuracy.reset()
f1.reset()
```

---

## 七、损失函数选择指南

| 任务 | 推荐损失函数 | 备注 |
|------|-------------|------|
| 多分类 (均衡) | CrossEntropyLoss | 标准选择 |
| 多分类 (不均衡) | CrossEntropyLoss + weight | 或 Focal Loss |
| 多分类 (标签噪声) | CrossEntropyLoss + label_smoothing | 防止过拟合噪声标签 |
| 二分类 | BCEWithLogitsLoss | 数值稳定 |
| 多标签 | BCEWithLogitsLoss | 每个标签独立 |
| 回归 | SmoothL1Loss / HuberLoss | 对异常值鲁棒 |
| 语义分割 | CrossEntropyLoss + DiceLoss | 组合使用 |
| 目标检测 | FocalLoss + GIoU | RetinaNet 系列 |
| 知识蒸馏 | KLDivLoss | 温度 T 软化 |
| 度量学习 | TripletMarginLoss | 学习嵌入空间 |

---

## 八、源码阅读指引

### torch/nn/modules/loss.py

| 类 | 关注点 |
|----|--------|
| `_Loss` | 基类，`reduction` 参数处理 |
| `CrossEntropyLoss` | 调用 `F.cross_entropy` |
| `BCEWithLogitsLoss` | 调用 `F.binary_cross_entropy_with_logits` |
| `NLLLoss` | 调用 `F.nll_loss` |

### torch/nn/functional.py

| 函数 | 关注点 |
|------|--------|
| `cross_entropy` | LogSumExp 数值稳定实现 |
| `binary_cross_entropy_with_logits` | 合并 sigmoid + BCE 的稳定实现 |
| `nll_loss` | 负对数似然的核心实现 |

---

## 本日关键词

`CrossEntropyLoss`, `BCEWithLogitsLoss`, `LogSoftmax`, `NLLLoss`, `LogSumExp`, `label_smoothing`, `pos_weight`, `MSELoss`, `SmoothL1Loss`, `HuberLoss`, `KLDivLoss`, `TripletMarginLoss`, `FocalLoss`, `DiceLoss`, `Accuracy`, `Top-K`, `Precision`, `Recall`, `F1`, `AUC`, `torchmetrics`
