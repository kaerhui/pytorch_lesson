# Day 4：训练循环基础块

---

## 一、model.train() 与 model.eval()

### 1.1 两种模式的核心差异

```python
model.train()   # 训练模式
model.eval()    # 评估模式
```

这两个方法会递归地设置模型中所有子模块的 `self.training` 属性：

```python
# nn.Module 源码
def train(self, mode: bool = True):
    self.training = mode
    for module in self.children():
        module.train(mode)
    return self

def eval(self):
    return self.train(False)
```

### 1.2 受影响的层详解

#### BatchNorm

| 特性 | train() | eval() |
|------|---------|--------|
| 使用的统计量 | 当前 batch 的 mean/var | running_mean/running_var |
| 是否更新 running 值 | 是 | 否 |
| 行为 | `y = (x - batch_mean) / sqrt(batch_var + eps) * weight + bias` | `y = (x - running_mean) / sqrt(running_var + eps) * weight + bias` |

```python
# BatchNorm 的 running_mean/running_var 更新逻辑 (train 模式):
# running_mean = (1 - momentum) * running_mean + momentum * batch_mean
# running_var = (1 - momentum) * running_var + momentum * batch_var
# 默认 momentum=0.1

# 初始值:
# running_mean = 0
# running_var = 1
# num_batches_tracked = 0
```

**为什么 eval 时用 running 值？**

- 小 batch 的统计量不稳定（方差大）
- running 值是训练过程中所有 batch 的加权平均，更稳定
- 推理时 batch_size 可能为 1，无法计算有意义的 batch 统计量

#### Dropout

| 特性 | train() | eval() |
|------|---------|--------|
| 行为 | 随机以概率 p 将神经元置零 | 不丢弃，全部保留 |
| 输出缩放 | 保留的神经元 × 1/(1-p) | 不缩放（训练时已缩放） |

```python
# Dropout 的两种实现方式:
# 1. Inverted Dropout (PyTorch 采用): 训练时除以 (1-p)
#    train: y = x * mask / (1-p)
#    eval:  y = x

# 2. Standard Dropout: 训练时不缩放，推理时乘以 (1-p)
#    train: y = x * mask
#    eval:  y = x * (1-p)

# PyTorch 选择 Inverted Dropout 的原因:
# 推理时不需要修改，速度更快
```

### 1.3 其他受影响的层

| 层 | train() 行为 | eval() 行为 |
|----|-------------|-------------|
| `BatchNorm1d/2d/3d` | 使用 batch 统计量 | 使用 running 统计量 |
| `SyncBatchNorm` | 跨进程同步统计量 | 使用 running 统计量 |
| `GroupNorm` | 不受影响 | 不受影响 (无 running 值) |
| `LayerNorm` | 不受影响 | 不受影响 |
| `InstanceNorm` | 使用 batch 统计量 | 使用 running 统计量 (可选) |
| `Dropout` | 随机丢弃 | 不丢弃 |
| `DropPath` | 随机丢弃路径 | 不丢弃 |
| `Alpha Dropout` | 自正则丢弃 | 不丢弃 |

### 1.4 常见错误

```python
# ❌ 忘记切换模式
model.train()
for data, target in train_loader:
    # 训练...
    pass

# 验证时忘记 eval
for data, target in val_loader:
    # BatchNorm 使用 batch 统计量 → 验证结果不稳定
    # Dropout 仍在丢弃 → 验证精度偏低
    output = model(data)

# ✅ 正确做法
model.eval()
with torch.no_grad():
    for data, target in val_loader:
        output = model(data)
model.train()  # 验证完切回训练模式
```

---

## 二、optimizer.zero_grad() 的必要性

### 2.1 梯度默认累加机制

PyTorch 的梯度默认是**累加**的，而非覆盖：

```python
x = torch.tensor([1.0], requires_grad=True)

# 第一次前向+反向
y = x ** 2
y.backward()
print(x.grad)  # tensor([2.])  → dy/dx = 2x = 2

# 第二次前向+反向 (没有 zero_grad)
y = x ** 3
y.backward()
print(x.grad)  # tensor([5.])  → 2 + 3 = 5 (累加了！)
```

### 2.2 为什么设计为累加？

1. **RNN 梯度累加**：BPTT 中梯度需要沿时间步累加
2. **GAN 训练**：生成器和判别器交替训练，需要分别累加梯度
3. **梯度累加技巧**：模拟更大的 batch_size（见下文）
4. **多损失函数**：多个 loss 分别 backward，梯度自动累加

### 2.3 zero_grad 的实现

```python
# optimizer.zero_grad() 的源码
def zero_grad(self, set_to_none=True):
    # set_to_none=True (默认): 将 grad 设为 None (更省内存)
    # set_to_none=False: 将 grad 设为 0
    for group in self.param_groups:
        for p in group['params']:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

# set_to_none=True 的优势:
# 1. 不需要分配全零 Tensor
# 2. backward 时直接创建新 Tensor，而非 += 累加
# 3. 对 Adam 等优化器，None 不会被更新 momentum/variance
```

---

## 三、loss.backward() 详解

### 3.1 backward 的完整流程

```
1. 检查输出是否为标量
   ├── 标量: 直接反向传播
   └── 非标量: 需要 gradient 参数

2. 从输出节点开始，沿 grad_fn 链做拓扑排序

3. 按逆拓扑序依次调用每个 Function 的 backward

4. 梯度累加到叶子节点的 .grad 属性

5. 释放中间计算图 (retain_graph=False 时)
```

### 3.2 retain_graph 参数

```python
x = torch.tensor([1.0], requires_grad=True)
y = x ** 2
z = y ** 2

# 第一次 backward
z.backward(retain_graph=True)  # 保留计算图
print(x.grad)  # tensor([4.])  → dz/dx = 4x³ = 4

# 第二次 backward (需要保留的计算图)
z.backward()
print(x.grad)  # tensor([8.])  → 4 + 4 = 8 (累加)

# 不指定 retain_graph 时，backward 后计算图被释放
# 再次 backward 会报错: RuntimeError: Trying to backward through the graph a second time
```

### 3.3 create_graph 参数

```python
# create_graph=True: 创建梯度的计算图 (用于高阶导数)
x = torch.tensor([2.0], requires_grad=True)
y = x ** 3

# 一阶导数
grad1 = torch.autograd.grad(y, x, create_graph=True)
print(grad1[0])  # tensor([12.])  → 3x² = 12

# 二阶导数
grad2 = torch.autograd.grad(grad1[0], x)
print(grad2[0])  # tensor([6.])  → 6x = 12
```

---

## 四、梯度累加技巧

### 4.1 原理

当 GPU 显存不足以容纳大 batch 时，可以通过梯度累加**模拟大 batch**：

```python
# 目标: 模拟 batch_size=256，但 GPU 只能跑 batch_size=64
# 策略: 每 4 个 mini-batch 才更新一次参数

accumulation_steps = 4
optimizer.zero_grad()

for i, (data, target) in enumerate(train_loader):
    output = model(data)
    loss = criterion(output, target) / accumulation_steps  # 注意除以累加步数
    loss.backward()  # 梯度累加

    if (i + 1) % accumulation_steps == 0:
        optimizer.step()       # 更新参数
        optimizer.zero_grad()  # 清零梯度
```

### 4.2 为什么 loss 要除以 accumulation_steps？

```python
# 不除以 accumulation_steps:
# total_loss = loss_1 + loss_2 + loss_3 + loss_4
# 梯度 = ∂(loss_1 + loss_2 + loss_3 + loss_4)/∂θ

# 除以 accumulation_steps:
# total_loss = (loss_1 + loss_2 + loss_3 + loss_4) / 4
# 梯度 = ∂((loss_1 + loss_2 + loss_3 + loss_4) / 4)/∂θ
#       = (grad_1 + grad_2 + grad_3 + grad_4) / 4

# 效果: 等价于 batch_size=256 时的梯度
```

### 4.3 梯度累加 vs 大 batch 的差异

| 特性 | 梯度累加 | 真实大 batch |
|------|----------|-------------|
| 梯度数学等价 | 是 | 是 |
| BatchNorm 行为 | 不同 (小 batch 统计) | 相同 (大 batch 统计) |
| 显存占用 | 低 | 高 |
| 训练速度 | 慢 (4次前向) | 快 (1次前向) |
| 正则化效果 | 略强 (小 batch 噪声) | 略弱 |

---

## 五、完整的训练循环

### 5.1 标准训练循环

```python
import torch
import torch.nn as nn
from torch.optim import SGD
from torch.utils.data import DataLoader

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for data, target in loader:
        data, target = data.to(device), target.to(device)

        # 1. 清零梯度
        optimizer.zero_grad()

        # 2. 前向传播
        output = model(data)

        # 3. 计算损失
        loss = criterion(output, target)

        # 4. 反向传播
        loss.backward()

        # 5. 更新参数
        optimizer.step()

        # 统计
        total_loss += loss.item() * data.size(0)
        _, predicted = output.max(1)
        total_correct += predicted.eq(target).sum().item()
        total_samples += data.size(0)

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)

            total_loss += loss.item() * data.size(0)
            _, predicted = output.max(1)
            total_correct += predicted.eq(target).sum().item()
            total_samples += data.size(0)

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy
```

### 5.2 带梯度累加的训练循环

```python
def train_with_accumulation(model, loader, criterion, optimizer, device, accumulation_steps=4):
    model.train()
    optimizer.zero_grad()
    total_loss = 0.0

    for i, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)

        output = model(data)
        loss = criterion(output, target) / accumulation_steps
        loss.backward()

        if (i + 1) % accumulation_steps == 0:
            # 可选: 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * accumulation_steps * data.size(0)

    return total_loss / len(loader.dataset)
```

### 5.3 带混合精度的训练循环

```python
from torch.cuda.amp import autocast, GradScaler

def train_with_amp(model, loader, criterion, optimizer, device):
    model.train()
    scaler = GradScaler()
    total_loss = 0.0

    for data, target in loader:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()

        with autocast():
            output = model(data)
            loss = criterion(output, target)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * data.size(0)

    return total_loss / len(loader.dataset)
```

---

## 六、torch.no_grad() 详解

### 6.1 作用

```python
with torch.no_grad():
    # 在此上下文中:
    # 1. 所有新创建的 Tensor requires_grad=False
    # 2. 不记录计算图
    # 3. 节省内存和计算
    output = model(input)
```

### 6.2 no_grad vs detach

```python
# no_grad: 上下文管理器，影响所有操作
with torch.no_grad():
    y = x * 2  # y.requires_grad = False

# detach: 只影响单个 Tensor
y = x.detach() * 2  # y.requires_grad = False
z = x * 2            # z.requires_grad = True (x 的计算图仍在)

# 区别:
# no_grad: 全局生效，不创建任何计算图节点
# detach:  只影响调用 detach 的 Tensor，其他操作正常记录
```

### 6.3 推理时的内存优化

```python
# ❌ 不用 no_grad: 保存所有中间激活用于反向传播
output = model(input)  # 占用大量显存

# ✅ 用 no_grad: 不保存中间激活
with torch.no_grad():
    output = model(input)  # 显存占用大幅减少

# 显存差异:
# ResNet50, batch_size=64, 输入 224x224
# 不用 no_grad: ~8 GB
# 用 no_grad:   ~2 GB
```

---

## 七、梯度裁剪 (Gradient Clipping)

### 7.1 为什么需要梯度裁剪

- 防止梯度爆炸（RNN/Transformer 常见）
- 限制参数更新幅度，训练更稳定
- 与学习率配合控制训练动态

### 7.2 两种裁剪方式

```python
# 方式1: 按范数裁剪 (最常用)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
# 如果梯度的 L2 范数 > max_norm，则缩放梯度
# gradient = gradient * (max_norm / ||gradient||)

# 方式2: 按值裁剪
torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=0.5)
# 将梯度裁剪到 [-clip_value, clip_value]

# 使用位置: backward() 之后，step() 之前
optimizer.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

### 7.3 clip_grad_norm_ 的实现原理

```python
# 伪代码
def clip_grad_norm_(parameters, max_norm, norm_type=2.0):
    # 1. 计算所有参数梯度的范数
    total_norm = 0.0
    for p in parameters:
        if p.grad is not None:
            total_norm += p.grad.data.norm(norm_type) ** norm_type
    total_norm = total_norm ** (1.0 / norm_type)

    # 2. 计算裁剪系数
    clip_coef = max_norm / (total_norm + 1e-6)

    # 3. 如果需要裁剪，缩放所有梯度
    if clip_coef < 1:
        for p in parameters:
            p.grad.data.mul_(clip_coef)

    return total_norm
```

---

## 八、学习率调度器 (LR Scheduler)

### 8.1 常用调度器

```python
from torch.optim.lr_scheduler import StepLR, MultiStepLR, ExponentialLR
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingWarmRestarts

optimizer = SGD(model.parameters(), lr=0.1)

# StepLR: 每隔 step_size 个 epoch 乘以 gamma
scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
# epoch 0-29: lr=0.1, epoch 30-59: lr=0.01, epoch 60-89: lr=0.001

# MultiStepLR: 在指定 epoch 乘以 gamma
scheduler = MultiStepLR(optimizer, milestones=[30, 60, 90], gamma=0.1)

# ExponentialLR: 每个 epoch 乘以 gamma
scheduler = ExponentialLR(optimizer, gamma=0.99)

# CosineAnnealingLR: 余弦退火
scheduler = CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)

# ReduceLROnPlateau: 指标不再下降时降低学习率
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10)

# OneCycleLR: 一周期策略 (超级收敛)
scheduler = OneCycleLR(optimizer, max_lr=0.1, total_steps=len(train_loader)*epochs)

# CosineAnnealingWarmRestarts: 带热重启的余弦退火
scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
```

### 8.2 调度器的使用方式

```python
# 方式1: epoch 级别调度
for epoch in range(num_epochs):
    train_one_epoch(...)
    val_loss = evaluate(...)
    scheduler.step()  # 在 epoch 结束后调用

# 方式2: batch 级别调度 (OneCycleLR)
for epoch in range(num_epochs):
    for data, target in train_loader:
        train_step(...)
        scheduler.step()  # 在每个 batch 后调用

# 方式3: 根据指标调度 (ReduceLROnPlateau)
for epoch in range(num_epochs):
    train_one_epoch(...)
    val_loss = evaluate(...)
    scheduler.step(val_loss)  # 传入监控指标
```

---

## 九、源码阅读指引

### torch/nn/modules/batchnorm.py

| 类/方法 | 关注点 |
|---------|--------|
| `_NormBase` | `running_mean`, `running_var`, `num_batches_tracked` |
| `_NormBase.forward` | `self.training` 分支：训练用 batch 统计，推理用 running 统计 |
| `BatchNorm2d` | 继承 `_NormBase`，实现 `_check_input_dim` |

### torch/autograd/__init__.py

| 函数 | 关注点 |
|------|--------|
| `backward` | 调用 `Variable._execution_engine.run_backward` |
| `grad` | 计算并返回梯度，不累加到 `.grad` |

### torch/optim/

| 文件 | 关注点 |
|------|--------|
| `optimizer.py` | `zero_grad`, `step`, `state_dict`, `add_param_group` |
| `lr_scheduler.py` | 各种调度器的 `step`, `get_lr` 实现 |

---

## 本日关键词

`model.train`, `model.eval`, `BatchNorm`, `Dropout`, `running_mean`, `running_var`, `zero_grad`, `set_to_none`, `backward`, `retain_graph`, `create_graph`, `no_grad`, `detach`, `梯度累加`, `accumulation_steps`, `梯度裁剪`, `clip_grad_norm_`, `clip_grad_value_`, `LR Scheduler`, `StepLR`, `CosineAnnealingLR`, `ReduceLROnPlateau`, `OneCycleLR`
