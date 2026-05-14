# Day 1：混合精度训练

---

## 一、为什么需要混合精度

### 1.1 FP32 的问题

标准训练使用 FP32 (float32)，每个数占 4 字节：
- 显存占用大
- 计算速度慢 (Tensor Core 对 FP16 更快)
- 带宽需求高

### 1.2 混合精度的核心思想

**前向用 FP16 加速，反向用 FP32 保精度**：

```
FP32 权重 (master copy)
  ↓ 转换为 FP16
FP16 前向传播 (快速)
  ↓ 计算 loss
FP32 loss (保持精度)
  ↓ 缩放 loss
FP16 反向传播 (快速)
  ↓ 缩放回 FP32 梯度
FP32 梯度更新 (保持精度)
```

### 1.3 混合精度的收益

| 指标 | FP32 | FP16 混合精度 | 提升 |
|------|------|--------------|------|
| 显存占用 | 1x | ~0.5x | 节省 50% |
| 训练速度 | 1x | 1.5-3x | 取决于 GPU |
| 模型精度 | 基准 | 几乎无损 | - |

---

## 二、torch.cuda.amp 使用

### 2.1 autocast

```python
from torch.cuda.amp import autocast

# autocast 上下文管理器: 自动将操作转为 FP16
with autocast():
    output = model(data)      # 自动 FP16
    loss = criterion(output, target)  # 损失计算保持 FP32

# autocast 装饰器
@autocast()
def forward(self, x):
    return self.layer(x)
```

### 2.2 autocast 的自动类型提升

```python
# autocast 不是所有操作都用 FP16，而是智能选择:

# FP16 操作 (计算密集型):
# - torch.matmul, torch.mm, torch.bmm
# - nn.Linear, nn.Conv2d, nn.GRU/LSTM
# - F.interpolate (mode='bilinear')

# FP32 操作 (精度敏感型):
# - torch.log, torch.exp, torch.pow
# - nn.BatchNorm, nn.LayerNorm
# - nn.CrossEntropyLoss, nn.Softmax
# - loss functions

# 自动提升规则:
# FP16 + FP16 → FP16
# FP16 + FP32 → FP32
# 精度敏感操作 → FP32
```

### 2.3 GradScaler

```python
from torch.cuda.amp import GradScaler

scaler = GradScaler(
    init_scale=2.**16,      # 初始缩放因子 (65536)
    growth_factor=2.0,       # 增长因子
    backoff_factor=0.5,      # 回退因子
    growth_interval=2000,    # 每N步尝试增长
    enabled=True,            # 是否启用
)
```

### 2.4 完整训练循环

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for epoch in range(num_epochs):
    for data, target in train_loader:
        optimizer.zero_grad()

        # 1. autocast 前向传播
        with autocast():
            output = model(data)
            loss = criterion(output, target)

        # 2. 缩放 loss 并反向传播
        scaler.scale(loss).backward()

        # 3. 可选: 梯度裁剪 (需要先 unscale)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # 4. 更新参数
        scaler.step(optimizer)

        # 5. 更新缩放因子
        scaler.update()
```

---

## 三、GradScaler 工作原理

### 3.1 为什么需要缩放

```
FP16 的最小正数: 2^(-24) ≈ 5.96e-8
深度学习中的小梯度可能 < 5.96e-8 → 下溢为 0

解决方案: 将 loss 乘以一个大数 S
  → 梯度也被放大 S 倍
  → 不会下溢
  → 更新前除以 S 恢复原始梯度
```

### 3.2 缩放因子调整策略

```
初始 scale = 65536 (2^16)

每 growth_interval 步:
  如果没有 inf/nan → scale *= growth_factor (×2)
  → scale 越来越大，直到出现 inf/nan

出现 inf/nan 时:
  scale *= backoff_factor (×0.5)
  跳过本次 optimizer.step()
  → scale 减小，避免溢出

动态平衡:
  scale 太大 → 频繁溢出 → 跳过更新
  scale 太小 → 梯度下溢 → 训练不稳定
```

### 3.3 GradScaler 的 step 方法详解

```python
# scaler.step(optimizer) 的内部逻辑:
def step(self, optimizer):
    # 1. 检查梯度中是否有 inf/nan
    if found_inf_or_nan:
        # 跳过本次更新
        optimizer.zero_grad()
        return

    # 2. 将梯度除以缩放因子
    for param in optimizer.params:
        if param.grad is not None:
            param.grad /= self._scale

    # 3. 执行正常的 optimizer.step()
    optimizer.step()

    # 4. 更新缩放因子 (在 scaler.update() 中)
```

---

## 四、FP16 vs BF16 详解

### 4.1 位宽对比

```
FP32 (1+8+23 = 32 bit):
  符号: 1 bit | 指数: 8 bit | 尾数: 23 bit

FP16 (1+5+10 = 16 bit):
  符号: 1 bit | 指数: 5 bit | 尾数: 10 bit

BF16 (1+8+7 = 16 bit):
  符号: 1 bit | 指数: 8 bit | 尾数: 7 bit
```

### 4.2 表示范围对比

| 数据类型 | 最小正数 | 最大值 | 精度(十进制) |
|----------|---------|--------|-------------|
| FP32 | 1.2e-38 | 3.4e38 | ~7 位 |
| FP16 | 5.96e-8 | 65504 | ~3 位 |
| BF16 | 1.2e-38 | 3.4e38 | ~2 位 |

### 4.3 选择指南

| 场景 | 推荐 | 原因 |
|------|------|------|
| A100/H100 训练 | BF16 | 范围大，不需要 GradScaler |
| V100 训练 | FP16 | V100 不支持 BF16 |
| 推理 | FP16 | 精度更高 |
| 大模型训练 | BF16 | 避免溢出 |

### 4.4 BF16 训练

```python
# BF16 不需要 GradScaler (表示范围与 FP32 相同)
with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
    output = model(data)
    loss = criterion(output, target)

loss.backward()
optimizer.step()
```

---

## 五、混合精度常见问题

### 5.1 loss 出现 NaN

```python
# 原因1: 缩放因子太大
# 解决: 降低 init_scale
scaler = GradScaler(init_scale=2.**10)

# 原因2: autocast 外部操作用了 FP16 数据
# 解决: 确保精度敏感操作在 autocast 外
with autocast():
    output = model(data)
    loss = criterion(output, target)
# loss 已经是 FP32，后续操作不需要 autocast
```

### 5.2 精度下降

```python
# 原因: 某些操作对 FP16 敏感
# 解决: 手动指定这些操作用 FP32
with autocast():
    output = model(data)
# 精度敏感操作放在 autocast 外
loss = sensitive_function(output, target)  # 自动 FP32
```

---

## 六、源码阅读指引

### torch/cuda/amp/

| 文件 | 关注点 |
|------|--------|
| `autocast_mode.py` | `autocast` 上下文管理器，类型提升规则 |
| `grad_scaler.py` | `GradScaler` 的 scale/unscale/step/update |

---

## 本日关键词

`autocast`, `GradScaler`, `FP16`, `BF16`, `混合精度`, `scale`, `unscale_`, `init_scale`, `growth_factor`, `backoff_factor`, `梯度下溢`, `梯度溢出`, `Tensor Core`, `autocast类型提升`, `master weights`
