# Day 5：模型压缩 — 剪枝与蒸馏

---

## 一、剪枝 (Pruning)

### 1.1 剪枝的分类

```
剪枝
├── 非结构化剪枝 (Unstructured)
│   └── 删除单个权重 (产生稀疏矩阵)
├── 结构化剪枝 (Structured)
│   └── 删除整个通道/层 (不产生稀疏，实际加速)
└── 全局剪枝 (Global)
    └── 在所有参数中全局排序剪枝
```

### 1.2 非结构化剪枝

```python
import torch.nn.utils.prune as prune

module = nn.Linear(10, 5)

# L1 非结构化剪枝: 删除绝对值最小的 30% 权重
prune.l1_unstructured(module, name='weight', amount=0.3)

# 查看剪枝效果
print(module.weight_orig)    # 原始权重 (未修改)
print(module.weight_mask)    # 剪枝 mask (0=被剪, 1=保留)
print(module.weight)         # weight_orig * weight_mask

# Random 非结构化剪枝
prune.random_unstructured(module, name='weight', amount=0.3)

# 迭代剪枝: 在已剪枝基础上继续剪
prune.l1_unstructured(module, name='weight', amount=0.3)
```

### 1.3 结构化剪枝

```python
# 按通道剪枝 (删除整个输出通道)
prune.ln_structured(
    module,
    name='weight',
    amount=0.3,     # 剪枝 30% 的通道
    n=2,            # L2 范数
    dim=0,          # 沿输出通道维度
)

# 效果: 30% 的输出通道被置零
# 优点: 可以实际减少计算量 (非结构化剪枝需要稀疏计算支持)
```

### 1.4 全局剪枝

```python
# 在所有参数中全局排序，统一剪枝
parameters_to_prune = [
    (model.conv1, 'weight'),
    (model.conv2, 'weight'),
    (model.fc1, 'weight'),
    (model.fc2, 'weight'),
]

prune.global_unstructured(
    parameters_to_prune,
    pruning_method=prune.L1Unstructured,
    amount=0.3,  # 全局剪枝 30%
)

# 效果: 某些层可能剪得多，某些层可能剪得少
# 比逐层均匀剪枝更合理
```

### 1.5 剪枝的永久化

```python
# 剪枝后，权重被替换为 forward_pre_hook
# module.weight = module.weight_orig * module.weight_mask

# 永久化: 移除 hook，将 mask 应用到权重
prune.remove(module, 'weight')
# 之后 module.weight 就是剪枝后的权重
# module.weight_orig 和 module.weight_mask 被删除
```

### 1.6 自定义剪枝策略

```python
class MyPruningMethod(prune.BasePruningMethod):
    """自定义剪枝方法"""
    PRUNING_TYPE = 'unstructured'

    def __init__(self, amount):
        super().__init__()
        self.amount = amount

    def compute_mask(self, t, default_mask):
        # t: 原始权重
        # default_mask: 已有的 mask
        # 返回: 新的 mask

        # 示例: 基于梯度大小的剪枝
        if t.grad is not None:
            threshold = torch.quantile(t.grad.abs().flatten(), self.amount)
            mask = t.grad.abs() > threshold
        else:
            mask = default_mask

        return mask * default_mask

# 使用
prune.CustomFromMask.apply(module, name='weight', amount=0.3)
```

---

## 二、知识蒸馏 (Knowledge Distillation)

### 2.1 核心思想

```
教师模型 (大、慢、准) → 指导 → 学生模型 (小、快、略准)

教师模型的"知识":
1. 硬标签 (Hard Label): 真实类别 (one-hot)
2. 软标签 (Soft Label): 教师模型的输出概率分布
   - 包含类别间的相似度信息 (暗知识/Dark Knowledge)
   - 例如: 猫和狗的概率比猫和汽车更接近
```

### 2.2 蒸馏损失函数

```python
import torch.nn as nn
import torch.nn.functional as F

def distillation_loss(student_logits, teacher_logits, labels, T=4.0, alpha=0.7):
    """
    知识蒸馏损失

    参数:
        student_logits: 学生模型输出 (未归一化)
        teacher_logits: 教师模型输出 (未归一化)
        labels: 真实标签
        T: 温度参数 (越大，软标签越平滑)
        alpha: 软标签损失的权重
    """
    # 软标签损失 (KL 散度)
    soft_loss = F.kl_div(
        F.log_softmax(student_logits / T, dim=1),
        F.softmax(teacher_logits / T, dim=1),
        reduction='batchmean',
    ) * (T * T)  # 乘以 T² 补偿缩放

    # 硬标签损失 (标准交叉熵)
    hard_loss = F.cross_entropy(student_logits, labels)

    # 总损失
    return alpha * soft_loss + (1 - alpha) * hard_loss
```

### 2.3 温度参数 T 的作用

```python
# T=1 (标准 softmax)
logits = torch.tensor([2.0, 1.0, 0.1])
probs = F.softmax(logits, dim=0)
# tensor([0.6590, 0.2424, 0.0986])  ← 分布尖锐

# T=4 (蒸馏 softmax)
probs_soft = F.softmax(logits / 4, dim=0)
# tensor([0.3836, 0.3312, 0.2852])  ← 分布平滑

# 温度越高:
# 1. 概率分布越平滑
# 2. 类别间的相似度信息越明显
# 3. "暗知识"越丰富
# 常用值: T=2~20
```

### 2.4 完整蒸馏训练循环

```python
class DistillationTrainer:
    def __init__(self, teacher, student, optimizer, T=4.0, alpha=0.7):
        self.teacher = teacher
        self.student = student
        self.optimizer = optimizer
        self.T = T
        self.alpha = alpha

        # 教师模型冻结
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False

    def train_step(self, data, labels):
        self.student.train()

        # 教师推理 (不需要梯度)
        with torch.no_grad():
            teacher_logits = self.teacher(data)

        # 学生推理
        student_logits = self.student(data)

        # 计算蒸馏损失
        loss = distillation_loss(
            student_logits, teacher_logits, labels,
            T=self.T, alpha=self.alpha,
        )

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()
```

### 2.5 不同蒸馏方式

| 方式 | 蒸馏内容 | 说明 |
|------|----------|------|
| Logit 蒸馏 | 输出 logits | 最经典，Hinton 2015 |
| Feature 蒸馏 | 中间特征图 | FitNets，需要适配层 |
| Attention 蒸馏 | Attention Map | 适合 Transformer |
| Relation 蒸馏 | 样本间关系 | 更高级的知识 |
| Self-Distillation | 自身做教师 | 同一模型不同阶段 |

### 2.6 Feature 蒸馏

```python
class FeatureDistillationLoss(nn.Module):
    def __init__(self, teacher_channels, student_channels):
        super().__init__()
        # 适配层: 学生特征 → 教师特征维度
        self.adapter = nn.Conv2d(student_channels, teacher_channels, 1)

    def forward(self, student_features, teacher_features):
        student_features = self.adapter(student_features)
        return F.mse_loss(student_features, teacher_features)
```

---

## 三、剪枝 + 蒸馏组合

### 3.1 常见组合策略

```
策略1: 先蒸馏，后剪枝
  大教师 → 蒸馏 → 小学生 → 剪枝 → 更小的模型

策略2: 先剪枝，后蒸馏
  大模型 → 剪枝 → 小模型 → 用原大模型蒸馏恢复精度

策略3: 剪枝 + 蒸馏同时
  在蒸馏训练过程中进行渐进式剪枝
```

### 3.2 渐进式剪枝 + 蒸馏

```python
def progressive_prune_distill(teacher, student, train_loader, optimizer,
                               initial_sparsity=0.0, final_sparsity=0.9,
                               num_epochs=100):
    for epoch in range(num_epochs):
        # 计算当前剪枝率 (余弦退火)
        current_sparsity = final_sparsity + (initial_sparsity - final_sparsity) * \
            (1 + math.cos(math.pi * epoch / num_epochs)) / 2

        # 每 N 个 epoch 剪枝一次
        if epoch % 5 == 0:
            for name, module in student.named_modules():
                if isinstance(module, nn.Conv2d):
                    prune.l1_unstructured(module, name='weight',
                                          amount=current_sparsity)

        # 蒸馏训练
        for data, target in train_loader:
            with torch.no_grad():
                teacher_logits = teacher(data)
            student_logits = student(data)
            loss = distillation_loss(student_logits, teacher_logits, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
```

---

## 四、源码阅读指引

### torch/nn/utils/prune.py

| 类/方法 | 关注点 |
|---------|--------|
| `PruningContainer` | 管理多个剪枝方法 |
| `L1Unstructured` | L1 非结构化剪枝 |
| `LnStructured` | Ln 结构化剪枝 |
| `GlobalUnstructured` | 全局非结构化剪枝 |
| `remove` | 永久化剪枝 |

---

## 本日关键词

`剪枝`, `非结构化剪枝`, `结构化剪枝`, `全局剪枝`, `L1Unstructured`, `LnStructured`, `weight_mask`, `weight_orig`, `prune.remove`, `知识蒸馏`, `软标签`, `硬标签`, `温度参数`, `KL散度`, `Feature蒸馏`, `Attention蒸馏`, `渐进式剪枝`, `暗知识`
