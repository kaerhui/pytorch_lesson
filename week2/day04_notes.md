# Day 4：Autograd 引擎 — Function 类

---

## 一、autograd.Function 的核心地位

### 1.1 计算图的节点

PyTorch 的自动求导系统中，每个计算操作对应一个 `autograd.Function` 实例。前向传播时创建 Function 节点，反向传播时调用其 `backward` 方法。

```
前向传播:
  x → [MulFunction] → y → [PowFunction] → z
       ↑ grad_fn=MulBackward    ↑ grad_fn=PowBackward

反向传播:
  z → [PowBackward] → y → [MulBackward] → x
       grad_output        grad_output       grad
```

### 1.2 内置 Function 与自定义 Function

```python
# PyTorch 内置的 Function (无需手动定义)
x = torch.tensor([2.0], requires_grad=True)
y = x * 3           # 自动创建 MulBackward0
z = y ** 2          # 自动创建 PowBackward0
z.backward()
print(x.grad)       # tensor([12.])

# 自定义 Function (需要手动定义 forward 和 backward)
class MyMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, factor):
        ctx.save_for_backward(x)
        return x * factor

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        return grad_output * 3, None  # 对应 forward 的两个输入
```

---

## 二、自定义 Function 的完整规范

### 2.1 基本模板

```python
class MyFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        """
        前向计算

        参数:
            ctx: 上下文对象，用于保存反向传播需要的信息
            *args: 输入参数 (可以是 Tensor 或其他类型)

        返回:
            计算结果 (Tensor)
        """
        # 1. 保存反向传播需要的信息
        ctx.save_for_backward(tensor1, tensor2)

        # 2. 保存非 Tensor 信息
        ctx.some_value = 42

        # 3. 执行前向计算
        output = ...
        return output

    @staticmethod
    def backward(ctx, *grad_outputs):
        """
        反向传播

        参数:
            ctx: 前向传播时的上下文
            *grad_outputs: 上一层传来的梯度 (与 forward 输出形状对应)

        返回:
            与 forward 输入参数一一对应的梯度
            不需要梯度的输入返回 None
        """
        # 1. 取出保存的信息
        tensor1, tensor2 = ctx.saved_tensors

        # 2. 计算梯度
        grad_input1 = ...
        grad_input2 = ...

        # 3. 返回梯度 (与 forward 参数一一对应)
        return grad_input1, grad_input2
```

### 2.2 使用自定义 Function

```python
# 方式1: 通过 apply 调用 (推荐)
output = MyFunction.apply(input, other_arg)

# 方式2: 创建实例 (不推荐)
# func = MyFunction()
# output = func(input)  # 旧式用法，已不推荐
```

---

## 三、ctx 上下文对象

### 3.1 ctx 的方法与属性

| 方法/属性 | 说明 |
|----------|------|
| `ctx.save_for_backward(*tensors)` | 保存反向传播需要的 Tensor |
| `ctx.saved_tensors` | 获取保存的 Tensor (元组) |
| `ctx.needs_input_grad` | 元组，标识哪些输入需要梯度 |
| `ctx.mark_non_differentiable()` | 标记某些输出不需要梯度 |
| `ctx.mark_dirty()` | 标记被就地修改的 Tensor |

### 3.2 save_for_backward 的必要性

```python
# ❌ 错误: 直接保存为属性
class BadFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.saved_input = x  # 直接保存
        return x.clamp(min=0)

    @staticmethod
    def backward(ctx, grad_output):
        x = ctx.saved_input  # 可能已被修改或释放!
        return grad_output * (x >= 0).float()

# ✅ 正确: 使用 save_for_backward
class GoodFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)  # 安全保存
        return x.clamp(min=0)

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors  # 保证数据有效
        return grad_output * (x >= 0).float()
```

**save_for_backward 的优势**：
1. **内存管理**：反向传播后自动释放保存的 Tensor
2. **版本追踪**：检测 Tensor 是否被就地修改
3. **Double backward 支持**：正确处理高阶导数
4. **引用计数**：避免不必要的内存占用

### 3.3 needs_input_grad

```python
class EfficientFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.save_for_backward(x)
        ctx.scale = scale
        return x * scale

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        # 只有第一个输入需要梯度
        if ctx.needs_input_grad[0]:
            grad_x = grad_output * ctx.scale
        else:
            grad_x = None
        # scale 是普通数值，不需要梯度
        return grad_x, None
```

---

## 四、经典自定义 Function 示例

### 4.1 自定义 ReLU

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

# 使用
relu = MyReLU.apply
output = relu(input)
```

### 4.2 自定义 Linear（带手动梯度）

```python
class CustomLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias=None):
        ctx.save_for_backward(input, weight, bias)
        output = input.mm(weight.t())
        if bias is not None:
            output += bias
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, bias = ctx.saved_tensors
        grad_input = grad_weight = grad_bias = None

        if ctx.needs_input_grad[0]:
            grad_input = grad_output.mm(weight)
        if ctx.needs_input_grad[1]:
            grad_weight = grad_output.t().mm(input)
        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum(dim=0)

        return grad_input, grad_weight, grad_bias
```

### 4.3 数值稳定的 LogSumExp

```python
class LogSumExpStable(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, dim):
        max_val, _ = input.max(dim=dim, keepdim=True)
        ctx.save_for_backward(input, max_val)
        ctx.dim = dim
        result = max_val.squeeze(dim) + torch.log(
            torch.exp(input - max_val).sum(dim=dim)
        )
        return result

    @staticmethod
    def backward(ctx, grad_output):
        input, max_val = ctx.saved_tensors
        dim = ctx.dim
        softmax = torch.exp(input - max_val)
        softmax = softmax / softmax.sum(dim=dim, keepdim=True)
        grad_input = grad_output.unsqueeze(dim) * softmax
        return grad_input, None
```

### 4.4 Straight-Through Estimator (STE)

```python
class STEQuantize(torch.autograd.Function):
    """前向量化，反向直通 (用于量化训练)"""
    @staticmethod
    def forward(ctx, input):
        return torch.round(input)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output  # 梯度直通，不经过量化

# 使用: 量化感知训练中的常见技巧
quantized = STEQuantize.apply(x)
```

---

## 五、Function 的标记方法

### 5.1 mark_non_differentiable

```python
class TopKFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, k):
        values, indices = input.topk(k, dim=-1)
        ctx.save_for_backward(input)
        ctx.k = k
        ctx.mark_non_differentiable(indices)  # indices 不需要梯度
        return values, indices

    @staticmethod
    def backward(ctx, grad_values, grad_indices):
        input, = ctx.saved_tensors
        grad_input = torch.zeros_like(input)
        # 只对 topk 位置传播梯度
        values, indices = input.topk(ctx.k, dim=-1)
        grad_input.scatter_(-1, indices, grad_values)
        return grad_input, None
```

### 5.2 mark_dirty

```python
class InplaceFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        # 就地修改 x
        x.add_(1)  # x 被就地修改
        ctx.mark_dirty(x)  # 标记为脏数据
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output
```

---

## 六、autograd 的数值验证

### 6.1 gradcheck

```python
from torch.autograd import gradcheck

# 验证自定义 Function 的梯度是否正确
input = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
weight = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)

test = gradcheck(CustomLinearFunction.apply, (input, weight), eps=1e-6, atol=1e-4)
print(f'Gradient check passed: {test}')

# 原理: 用有限差分法 (f(x+ε) - f(x-ε)) / (2ε) 近似梯度
# 要求: 输入必须是 float64 (double) 以保证数值精度
```

### 6.2 gradgradcheck (二阶梯度验证)

```python
from torch.autograd import gradgradcheck

# 验证二阶梯度
test = gradgradcheck(CustomLinearFunction.apply, (input, weight))
print(f'Second-order gradient check passed: {test}')
```

---

## 七、源码阅读指引

### torch/autograd/function.py

| 类/方法 | 关注点 |
|---------|--------|
| `Function` | 基类，`apply` 方法的实现 |
| `Function.apply` | 设置 ctx，调用 forward，构建计算图 |
| `Function.__init__` | 已废弃，不应使用 |
| `OnceDifferentiable` | 只允许一次 backward |

### torch/autograd/

| 文件 | 关注点 |
|------|--------|
| `function.py` | Function 基类定义 |
| `variable.py` | Tensor 的 grad_fn 属性 |
| `anomaly_mode.py` | detect_anomaly 的实现 |

---

## 本日关键词

`autograd.Function`, `forward`, `backward`, `ctx`, `save_for_backward`, `saved_tensors`, `needs_input_grad`, `mark_non_differentiable`, `mark_dirty`, `apply`, `gradcheck`, `gradgradcheck`, `STE`, `Straight-Through Estimator`, `数值稳定`, `有限差分法`
