# Day 3：自定义层与算子

---

## 一、nn.Parameter 与普通 Tensor 的区别

### 1.1 核心差异

| 特性 | nn.Parameter | torch.Tensor |
|------|-------------|-------------|
| 自动注册到 Module | 是 | 否 |
| requires_grad 默认值 | True | False |
| 出现在 parameters() | 是 | 否 |
| 出现在 state_dict | 是 | 否 |
| model.to() 自动转移 | 是 | 否 |
| 类型 | Parameter (Tensor 子类) | Tensor |

### 1.2 常见陷阱

```python
class BadLayer(nn.Module):
    def __init__(self):
        super().__init__()
        # ❌ 普通 Tensor: 不被 Module 管理
        self.weight = torch.randn(10, 5)
        # 问题: model.to('cuda') 不会转移 weight
        # 问题: model.state_dict() 不包含 weight

class GoodLayer(nn.Module):
    def __init__(self):
        super().__init__()
        # ✅ Parameter: 被 Module 管理
        self.weight = nn.Parameter(torch.randn(10, 5))
```

---

## 二、自定义层的实现模式

### 2.1 基本模式：无参数层

```python
class ReLU(nn.Module):
    def __init__(self, inplace=False):
        super().__init__()
        self.inplace = inplace

    def forward(self, x):
        return torch.relu_(x) if self.inplace else torch.relu(x)

# 或者用 nn.Functional
class ReLU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return F.relu(x)
```

### 2.2 有参数层

```python
class CustomLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_features))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / fan_in**0.5
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)

    def extra_repr(self):
        return f'in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}'
```

### 2.3 带子模块的层

```python
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = F.relu(out)
        return out
```

### 2.4 动态层

```python
class DynamicLinear(nn.Module):
    def __init__(self, in_features, max_out_features):
        super().__init__()
        self.in_features = in_features
        self.max_out_features = max_out_features
        self.weight = nn.Parameter(torch.randn(max_out_features, in_features))
        self.bias = nn.Parameter(torch.randn(max_out_features))
        self.active_out = max_out_features

    def forward(self, x):
        return F.linear(x, self.weight[:self.active_out], self.bias[:self.active_out])

    def prune_output(self, num_to_keep):
        self.active_out = num_to_keep
```

---

## 三、参数初始化

### 3.1 初始化的重要性

```python
# ❌ 不初始化: 默认随机初始化可能导致:
# 1. 梯度消失/爆炸
# 2. 训练不收敛
# 3. 训练速度慢

# ✅ 合理初始化:
# 1. 保持各层激活值方差稳定
# 2. 保持各层梯度方差稳定
# 3. 加速收敛
```

### 3.2 常用初始化方法

```python
import torch.nn.init as init

# Xavier/Glorot 初始化 (适用于 Sigmoid/Tanh)
# 方差 = 2 / (fan_in + fan_out)
init.xavier_uniform_(layer.weight)    # 均匀分布
init.xavier_normal_(layer.weight)     # 正态分布

# Kaiming/He 初始化 (适用于 ReLU/LeakyReLU)
# 方差 = 2 / fan_in (mode='fan_in')
init.kaiming_uniform_(layer.weight, mode='fan_in', nonlinearity='relu')
init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')

# 正态分布初始化
init.normal_(layer.weight, mean=0.0, std=0.02)

# 均匀分布初始化
init.uniform_(layer.weight, a=-0.1, b=0.1)

# 常数初始化
init.constant_(layer.weight, 0.0)
init.constant_(layer.bias, 0.0)
init.ones_(layer.weight)
init.zeros_(layer.bias)

# 正交初始化
init.orthogonal_(layer.weight)

# 稀疏初始化
init.sparse_(layer.weight, sparsity=0.1, std=0.01)

# Dirac 初始化 (保持特征)
init.dirac_(layer.weight)
```

### 3.3 初始化方法选择指南

| 激活函数 | 推荐初始化 | 原因 |
|----------|-----------|------|
| ReLU / LeakyReLU | Kaiming (He) | 保持正向传播方差 |
| Sigmoid / Tanh | Xavier (Glorot) | 保持正反向传播方差 |
| GELU / Swish | Kaiming 或 Xavier | 实验选择 |
| 无激活 (输出层) | Xavier 或小正态 | 避免初始输出过大 |
| Embedding | 正态 N(0, 0.02) | Transformer 常用 |
| Bias | 0 | 标准做法 |

### 3.4 批量初始化

```python
def init_weights(m):
    if isinstance(m, nn.Linear):
        init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            init.zeros_(m.bias)
    elif isinstance(m, nn.Conv2d):
        init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            init.zeros_(m.bias)
    elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
        init.ones_(m.weight)
        init.zeros_(m.bias)

model.apply(init_weights)
```

---

## 四、nn.functional vs nn.Module

### 4.1 何时用 functional，何时用 Module

| 场景 | 选择 | 原因 |
|------|------|------|
| 有可学习参数 | nn.Module | 需要注册参数 |
| 无参数的固定操作 | F.xxx | 更轻量 |
| 需要训练/推理模式切换 | nn.Module | 如 Dropout, BatchNorm |
| 临时计算 | F.xxx | 不需要管理状态 |

```python
# nn.Module 版 (有状态)
dropout = nn.Dropout(p=0.5)
out = dropout(x)  # train 时丢弃, eval 时不丢弃

# F 版 (无状态)
out = F.dropout(x, p=0.5, training=self.training)  # 需要手动传 training

# 推荐: 在 Module 的 forward 中使用 F
class MyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(10, 5))

    def forward(self, x):
        return F.linear(x, self.weight)  # 用 F 而不是再创建 nn.Linear
```

---

## 五、extra_repr 自定义打印

```python
class CustomLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_features))

    def extra_repr(self):
        """自定义 print(model) 时的输出"""
        return f'in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}'

print(CustomLinear(10, 5))
# CustomLinear(in_features=10, out_features=5, bias=True)
```

---

## 六、常见自定义层示例

### 6.1 Layer Normalization

```python
class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return self.weight * x_norm + self.bias
```

### 6.2 Scaled Dot-Product Attention

```python
class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / d_k**0.5

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        return torch.matmul(attn, value), attn
```

### 6.3 Swish / SiLU 激活

```python
class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)
    # 等价于 nn.SiLU()
```

---

## 七、源码阅读指引

### torch/nn/init.py

| 函数 | 关注点 |
|------|--------|
| `_calculate_fan_in_and_fan_out` | 计算 fan_in/fan_out |
| `kaiming_uniform_` | He 初始化的均匀分布版本 |
| `xavier_uniform_` | Glorot 初始化 |
| `_no_grad_uniform_` | 装饰器，在 no_grad 下执行 |

### torch/nn/modules/linear.py

| 类 | 关注点 |
|----|--------|
| `Linear` | `__init__` 中参数创建和初始化 |
| `Linear.forward` | 调用 `F.linear` |

---

## 本日关键词

`nn.Parameter`, `自定义层`, `reset_parameters`, `extra_repr`, `nn.init`, `Kaiming初始化`, `Xavier初始化`, `fan_in`, `fan_out`, `F.xxx vs nn.Module`, `参数初始化`, `权重初始化`, `正交初始化`, `稀疏初始化`, `apply`
