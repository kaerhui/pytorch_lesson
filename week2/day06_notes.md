# Day 6：高阶导数与梯度检查

---

## 一、torch.autograd.grad 详解

### 1.1 基本用法

```python
import torch

# torch.autograd.grad(outputs, inputs, grad_outputs=None, retain_graph=None,
#                      create_graph=False, allow_unused=False)

x = torch.tensor([2.0], requires_grad=True)
y = x ** 3

# 计算一阶导数
grad1 = torch.autograd.grad(y, x)
print(grad1[0])  # tensor([12.])  → 3x² = 3*4 = 12

# 与 backward 的区别:
# backward: 梯度累加到 x.grad
# grad: 直接返回梯度，不修改 x.grad
```

### 1.2 多输入多输出

```python
x = torch.tensor([2.0], requires_grad=True)
w = torch.tensor([3.0], requires_grad=True)
y = x * w + x ** 2

# 同时计算对多个输入的梯度
grads = torch.autograd.grad(y, (x, w))
print(grads[0])  # tensor([7.])  → dy/dx = w + 2x = 3 + 4 = 7
print(grads[1])  # tensor([2.])  → dy/dw = x = 2
```

### 1.3 grad_outputs 参数

```python
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2  # 非标量输出

# 非标量输出需要指定 grad_outputs
# grad_outputs 相当于 ∂L/∂y
grad = torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y))
print(grad[0])  # tensor([2., 4., 6.])  → 2x

# 等价于 y.sum().backward()
```

---

## 二、高阶导数

### 2.1 create_graph 参数

```python
x = torch.tensor([2.0], requires_grad=True)
y = x ** 3

# create_graph=False (默认): 反向后释放计算图
grad1 = torch.autograd.grad(y, x, create_graph=False)
# grad1[0] 是普通 Tensor，没有 grad_fn

# create_graph=True: 保留计算图，支持高阶导数
grad1 = torch.autograd.grad(y, x, create_graph=True)
print(grad1[0])           # tensor([12.], grad_fn=<MulBackward0>)
print(grad1[0].grad_fn)   # <MulBackward0>  ← 有 grad_fn!
```

### 2.2 二阶导数

```python
x = torch.tensor([2.0], requires_grad=True)
y = x ** 3

# 一阶导数 (保留计算图)
grad1 = torch.autograd.grad(y, x, create_graph=True)[0]
print(grad1)  # tensor([12.])  → 3x²

# 二阶导数
grad2 = torch.autograd.grad(grad1, x)[0]
print(grad2)  # tensor([12.])  → 6x = 12

# 三阶导数
grad2_with_graph = torch.autograd.grad(grad1, x, create_graph=True)[0]
grad3 = torch.autograd.grad(grad2_with_graph, x)[0]
print(grad3)  # tensor([6.])  → 6
```

### 2.3 Hessian 矩阵

```python
def hessian(f, x):
    """计算 Hessian 矩阵 (二阶偏导数矩阵)"""
    n = x.numel()
    hess = torch.zeros(n, n)

    # 一阶导数
    grad1 = torch.autograd.grad(f(x), x, create_graph=True)[0]

    for i in range(n):
        # 对每个一阶导数再求导
        grad2 = torch.autograd.grad(grad1[i], x, retain_graph=True)[0]
        hess[i] = grad2

    return hess

x = torch.tensor([1.0, 2.0], requires_grad=True)
f = lambda x: (x ** 2).sum() + x[0] * x[1]

H = hessian(f, x)
print(H)
# tensor([[2., 1.],
#         [1., 2.]])
```

### 2.4 Jacobian 矩阵

```python
def jacobian(f, x):
    """计算 Jacobian 矩阵"""
    n_out = f(x).numel()
    n_in = x.numel()
    jac = torch.zeros(n_out, n_in)

    y = f(x)
    for i in range(n_out):
        grad = torch.autograd.grad(y[i], x, retain_graph=True)[0]
        jac[i] = grad

    return jac

x = torch.tensor([1.0, 2.0], requires_grad=True)
f = lambda x: torch.stack([x[0]**2, x[0]*x[1], x[1]**2])

J = jacobian(f, x)
print(J)
# tensor([[2., 0.],
#         [2., 1.],
#         [0., 4.]])
```

---

## 三、torch.autograd.functional

### 3.1 内置高阶导数工具

```python
from torch.autograd.functional import jacobian, hessian, jvp, vjp

# Jacobian
x = torch.tensor([1.0, 2.0], requires_grad=True)
def f(x):
    return torch.stack([x[0]**2, x[0]*x[1], x[1]**2])

J = jacobian(f, x)

# Hessian
def scalar_f(x):
    return (x ** 2).sum() + x[0] * x[1]

H = hessian(scalar_f, x)
```

### 3.2 JVP (Jacobian-Vector Product)

```python
# JVP: 前向模式自动微分
# 计算 J @ v，其中 J 是 Jacobian，v 是向量
# 适用于输入维度小于输出维度的场景

from torch.autograd.functional import jvp

x = torch.tensor([1.0, 2.0])
v = torch.tensor([1.0, 0.0])  # 方向向量

def f(x):
    return torch.stack([x[0]**2, x[0]*x[1], x[1]**2])

value, jvp_result = jvp(f, x, v)
```

### 3.3 VJP (Vector-Jacobian Product)

```python
# VJP: 反向模式自动微分 (即标准 backward)
# 计算 v^T @ J，其中 J 是 Jacobian，v 是向量
# 适用于输出维度小于输入维度的场景 (深度学习的典型场景)

from torch.autograd.functional import vjp

x = torch.tensor([1.0, 2.0])
v = torch.tensor([1.0, 1.0, 1.0])  # 输出方向

def f(x):
    return torch.stack([x[0]**2, x[0]*x[1], x[1]**2])

value, vjp_result = vjp(f, x, v)
```

---

## 四、梯度惩罚 (Gradient Penalty)

### 4.1 WGAN-GP 的梯度惩罚

```python
def gradient_penalty(critic, real_data, fake_data, device):
    """WGAN-GP 的梯度惩罚项"""
    batch_size = real_data.size(0)
    alpha = torch.rand(batch_size, 1, 1, 1, device=device)
    interpolated = (alpha * real_data + (1 - alpha) * fake_data).requires_grad_(True)

    d_interpolated = critic(interpolated)

    # 计算梯度 (需要 create_graph=True)
    gradients = torch.autograd.grad(
        outputs=d_interpolated,
        inputs=interpolated,
        grad_outputs=torch.ones_like(d_interpolated),
        create_graph=True,
        retain_graph=True,
    )[0]

    gradients = gradients.view(batch_size, -1)
    gradient_norm = gradients.norm(2, dim=1)
    penalty = ((gradient_norm - 1) ** 2).mean()
    return penalty
```

### 4.2 正则化中的梯度惩罚

```python
# L2 梯度惩罚 (R1 正则化)
def r1_penalty(real_data, critic):
    real_data.requires_grad_(True)
    real_scores = critic(real_data)
    gradients = torch.autograd.grad(
        outputs=real_scores,
        inputs=real_data,
        grad_outputs=torch.ones_like(real_scores),
        create_graph=True,
    )[0]
    return gradients.pow(2).reshape(real_data.shape[0], -1).sum(1).mean()
```

---

## 五、torch.autograd.profiler

### 5.1 基本性能分析

```python
with torch.autograd.profiler.profile() as prof:
    output = model(input)
    loss = criterion(output, target)
    loss.backward()

# 按 CPU 时间排序
print(prof.key_averages().table(sort_by='cpu_time_total', row_limit=10))

# 按 CUDA 时间排序 (需要 CUDA)
print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=10))
```

### 5.2 profile with record_shapes

```python
with torch.autograd.profiler.profile(record_shapes=True) as prof:
    output = model(input)
    loss.backward()

# 查看每个操作的形状信息
for evt in prof.key_averages():
    print(f'{evt.key}: shapes={evt.input_shapes}, cpu_time={evt.cpu_time_total:.0f}us')
```

### 5.3 导出 Chrome Trace

```python
with torch.autograd.profiler.profile() as prof:
    output = model(input)
    loss.backward()

# 导出为 Chrome Trace 格式
prof.export_chrome_trace('trace.json')
# 在 Chrome 浏览器打开 chrome://tracing/ 加载 trace.json
```

---

## 六、torch.profiler (新版)

### 6.1 TensorBoard 插件集成

```python
from torch.profiler import profile, record_function, ProfilerActivity

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
    on_trace_ready=torch.profiler.tensorboard_trace_handler('./log_dir'),
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
) as prof:
    for step, (data, target) in enumerate(train_loader):
        with record_function('forward'):
            output = model(data)
        with record_function('backward'):
            loss = criterion(output, target)
            loss.backward()
        with record_function('optimizer_step'):
            optimizer.step()
            optimizer.zero_grad()
        prof.step()
```

---

## 七、源码阅读指引

### torch/autograd/

| 文件 | 关注点 |
|------|--------|
| `__init__.py` | `grad`, `backward` 入口 |
| `functional.py` | `jacobian`, `hessian`, `jvp`, `vjp` |
| `profiler.py` | 旧版 profiler |
| `anomaly_mode.py` | `detect_anomaly` |

### torch/profiler/

| 文件 | 关注点 |
|------|--------|
| `profiler.py` | 新版 profiler API |
| `tensorboard_trace_handler.py` | TensorBoard 集成 |

---

## 本日关键词

`torch.autograd.grad`, `create_graph`, `高阶导数`, `二阶导数`, `Hessian`, `Jacobian`, `JVP`, `VJP`, `前向模式`, `反向模式`, `梯度惩罚`, `WGAN-GP`, `profiler`, `record_function`, `Chrome Trace`, `profile_memory`, `record_shapes`
