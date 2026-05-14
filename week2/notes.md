# 第2周：模型构建与 Autograd 源码深度剖析

## 本周目标
触及 PyTorch 灵魂，读得懂 Module 和 autograd 的每一行核心代码。

---

## Day 1：nn.Module 注册机制

### 1.1 __setattr__ 拦截

`nn.Module` 重写了 `__setattr__`，当你给模块属性赋值时：
- 如果值是 `nn.Parameter` → 存入 `_parameters` 字典
- 如果值是 `nn.Module` → 存入 `_modules` 字典
- 如果值是 `Tensor` 且不是 Parameter → 存入 `_buffers` 字典
- 其他 → 正常属性赋值

```python
import torch.nn as nn

class MyModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(10, 5))  # → _parameters
        self.sub_module = nn.Linear(5, 3)                 # → _modules
        self.register_buffer('running_mean', torch.zeros(10))  # → _buffers
        self.some_value = 42                               # → 普通属性
```

### 1.2 核心字典结构

| 字典 | 内容 | 示例 |
|------|------|------|
| `_parameters` | `nn.Parameter` 对象 | 权重、偏置 |
| `_modules` | 子模块 | `nn.Linear`, `nn.Conv2d` |
| `_buffers` | 非 Parameter 的 Tensor | BN 的 running_mean/var |

### 1.3 register_buffer vs register_parameter

| 特性 | register_parameter | register_buffer |
|------|-------------------|-----------------|
| 是否参与梯度计算 | 是 | 否 |
| 是否出现在 state_dict | 是 | 是 |
| 典型用途 | 可学习权重 | BN 统计量、mask |
| requires_grad | 默认 True | 默认 False |

### 1.4 遍历方法

```python
model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))

# children(): 直接子模块（一层）
for child in model.children():
    print(child)

# modules(): 所有模块（递归）
for module in model.modules():
    print(module)

# named_parameters(): 所有参数（递归）
for name, param in model.named_parameters():
    print(name, param.shape)
```

### 关键源码阅读
- `torch/nn/modules/module.py`：`__init__`, `_apply`, `train`, `eval`, `state_dict`, `load_state_dict`

---

## Day 2：参数管理与状态字典

### 2.1 state_dict 内部遍历逻辑

`state_dict()` 递归遍历所有模块的 `_parameters` 和 `_buffers`，以模块路径为 key：

```python
model = nn.Sequential(
    nn.Linear(10, 5),   # key: "0.weight", "0.bias"
    nn.ReLU(),
    nn.Linear(5, 2),    # key: "2.weight", "2.bias"
)
sd = model.state_dict()
# OrderedDict([
#   ('0.weight', ...), ('0.bias', ...),
#   ('2.weight', ...), ('2.bias', ...)
# ])
```

### 2.2 load_state_dict 细节

```python
# strict=True（默认）: key 必须完全匹配
model.load_state_dict(state_dict, strict=True)

# strict=False: 允许 key 不匹配（迁移学习常用）
model.load_state_dict(state_dict, strict=False)

# _version 兼容性处理
# BN 的 num_batches_tracked 在不同版本间可能有差异
# load_state_dict 内部会调用 _load_from_state_dict 做版本兼容
```

### 2.3 __getattr__ 拦截

```python
# 当访问 model.fc 时，先查 _modules，再查 _parameters，再查 _buffers
# 这就是为什么 self.fc = nn.Linear(...) 后可以直接 model.fc 访问
```

### 2.4 迁移学习中的参数管理

```python
# 冻结特征提取层
for param in model.features.parameters():
    param.requires_grad = False

# 只训练分类层
optimizer = optim.Adam(model.classifier.parameters(), lr=1e-3)
```

---

## Day 3：自定义层与算子

### 3.1 用 nn.Module 实现任意层

```python
class CustomLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(out_features))
        nn.init.kaiming_uniform_(self.weight)

    def forward(self, x):
        return x @ self.weight.t() + self.bias
```

### 3.2 nn.Parameter 与普通 Tensor 区别

| 特性 | nn.Parameter | Tensor |
|------|-------------|--------|
| 自动注册到模块 | 是 | 否 |
| requires_grad 默认 | True | False |
| 出现在 parameters() | 是 | 否 |
| 出现在 state_dict | 是 | 否 |

### 3.3 参数初始化

```python
import torch.nn.init as init

# Kaiming 初始化（ReLU 激活）
init.kaiming_uniform_(layer.weight, mode='fan_in', nonlinearity='relu')

# Xavier 初始化（Sigmoid/Tanh 激活）
init.xavier_uniform_(layer.weight)

# 正态分布初始化
init.normal_(layer.weight, mean=0.0, std=0.02)

# 常数初始化
init.constant_(layer.bias, 0.0)
```

### 关键源码阅读
- `torch/nn/init.py`：各初始化函数源码

---

## Day 4：Autograd 引擎 — Function 类

### 4.1 自定义 Function

`torch.autograd.Function` 是 PyTorch 自动求导的基石。每个计算节点都是 Function 的实例：

```python
class MyReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return input.clamp(min=0)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad_input[input < 0] = 0
        return grad_input
```

### 4.2 forward 与 backward 签名

- `forward(ctx, *args)`: 前向计算，ctx 是上下文对象
- `backward(ctx, *grad_outputs)`: 反向传播，grad_outputs 是上一层传来的梯度

### 4.3 ctx.save_for_backward

- **必须用** `save_for_backward` 而非直接存为属性
- 原因：释放内存管理、版本追踪、double backward 支持
- 只能保存 Tensor

### 4.4 使用自定义 Function

```python
my_relu = MyReLU.apply  # 注意用 .apply 调用
output = my_relu(input)
```

### 关键源码阅读
- `torch/autograd/function.py`：`Function`, `InplaceFunction`, `NestedIOFunction`

---

## Day 5：计算图构建与执行

### 5.1 Tensor 的 .grad_fn 链

```python
x = torch.tensor([2.0], requires_grad=True)
y = x * 3
z = y ** 2

print(z.grad_fn)           # <PowBackward0>
print(z.grad_fn.next_functions)  # ((<MulBackward0>, 0),)
print(z.grad_fn.next_functions[0][0].next_functions)  # ((<AccumulateGrad>, 0),)
```

### 5.2 反向传播的拓扑排序执行

`backward()` 的工作流程：
1. 从输出 Tensor 开始
2. 沿 grad_fn 链做拓扑排序
3. 按逆拓扑序依次执行每个 Function 的 backward
4. 梯度累加到叶子节点的 `.grad`

### 5.3 叶子节点与梯度累积

- **叶子节点**：直接创建的 `requires_grad=True` 的 Tensor
- **非叶子节点**：由运算产生的 Tensor
- 叶子节点的梯度默认**累积**，非叶子节点默认不保存梯度

```python
x = torch.tensor([1.0], requires_grad=True)  # 叶子节点
y = x * 2                                      # 非叶子节点
z = y * 3
z.backward()

print(x.grad)   # tensor([6.])  — 叶子节点保存梯度
print(y.grad)   # None          — 非叶子节点默认不保存

# 保留非叶子节点梯度
y.retain_grad()
```

---

## Day 6：高阶导数与梯度检查

### 6.1 torch.autograd.grad

```python
x = torch.tensor([2.0], requires_grad=True)
y = x ** 3

# 一阶导数
grad1 = torch.autograd.grad(y, x, create_graph=True)[0]
print(grad1)  # tensor([12.])  → 3x^2

# 二阶导数
grad2 = torch.autograd.grad(grad1, x)[0]
print(grad2)  # tensor([12.])  → 6x
```

### 6.2 create_graph=True

- 默认 `create_graph=False`：反向传播后释放计算图
- `create_graph=True`：保留计算图，支持高阶导数
- 用途：梯度惩罚、元学习

### 6.3 torch.autograd.profiler

```python
with torch.autograd.profiler.profile() as prof:
    output = model(input)
    loss = criterion(output, target)
    loss.backward()

print(prof.key_averages().table(sort_by='cpu_time_total'))
```

---

## Day 7：梯度钩子与调试

### 7.1 register_hook（Tensor 级别）

```python
x = torch.randn(3, requires_grad=True)
h = x.register_hook(lambda grad: print(f"梯度: {grad}"))
y = (x ** 2).sum()
y.backward()
h.remove()  # 用完移除
```

### 7.2 register_full_backward_hook（Module 级别）

```python
def backward_hook(module, grad_input, grad_output):
    print(f"{module.__class__.__name__}:")
    print(f"  grad_input: {[g.shape if g is not None else None for g in grad_input]}")
    print(f"  grad_output: {[g.shape if g is not None else None for g in grad_output]}")

layer = nn.Linear(10, 5)
layer.register_full_backward_hook(backward_hook)
```

### 7.3 梯度消失/爆炸断点定位

```python
def gradient_monitor(module, grad_input, grad_output):
    for i, g in enumerate(grad_input):
        if g is not None:
            if g.norm() < 1e-7:
                print(f"⚠️ {module.__class__.__name__} 输入梯度接近零!")
            elif g.norm() > 1000:
                print(f"⚠️ {module.__class__.__name__} 输入梯度爆炸!")

for module in model.modules():
    if len(list(module.parameters())) > 0:
        module.register_full_backward_hook(gradient_monitor)
```

---

## 第2周关键词速查

`nn.Module`, `register_parameter`, `register_buffer`, `state_dict`, `load_state_dict`, `nn.Parameter`, `apply`, `train/eval`, `zero_grad`, `autograd.Function`, `ctx.save_for_backward`, `backward`, `grad_fn`, `leaf_tensor`, `retain_graph`, `create_graph`, `torch.autograd.grad`, `register_hook`, `backward_hook`, `profiler`
