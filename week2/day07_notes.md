# Day 7：梯度钩子与调试

---

## 一、Tensor 级别的钩子

### 1.1 register_hook

```python
# register_hook: 在梯度计算完成后、累加到 .grad 之前执行
# 签名: hook(grad) -> Tensor or None

x = torch.randn(3, requires_grad=True)

# 打印梯度
h = x.register_hook(lambda grad: print(f'x.grad = {grad}'))

y = (x ** 2).sum()
y.backward()
# 输出: x.grad = tensor([..., ..., ...])

h.remove()  # 用完移除钩子
```

### 1.2 修改梯度

```python
x = torch.randn(3, requires_grad=True)

# 梯度裁剪 (通过 hook)
def clip_hook(grad):
    return grad.clamp(-1, 1)

h = x.register_hook(clip_hook)

y = (x ** 3).sum()
y.backward()
print(x.grad)  # 梯度被裁剪到 [-1, 1]

h.remove()
```

### 1.3 梯度缩放

```python
# 按层缩放梯度
def scale_hook(scale):
    def hook(grad):
        return grad * scale
    return hook

# 冻结某些梯度
def freeze_hook(grad):
    return torch.zeros_like(grad)  # 返回零梯度
```

### 1.4 register_hook 的执行时机

```
反向传播流程:
  ... → 计算 grad → [register_hook 执行] → 累加到 .grad → ...

注意:
1. hook 在梯度累加之前执行
2. hook 返回的 Tensor 会替换原始梯度
3. hook 返回 None 则不修改梯度
4. 多个 hook 按注册顺序执行
```

---

## 二、Module 级别的钩子

### 2.1 register_forward_hook

```python
# forward_hook: 在 forward 执行后调用
# 签名: hook(module, input, output) -> None or modified output

layer = nn.Linear(10, 5)

def forward_hook(module, input, output):
    print(f'{module.__class__.__name__} forward:')
    print(f'  input shape: {input[0].shape}')
    print(f'  output shape: {output.shape}')

handle = layer.register_forward_hook(forward_hook)

x = torch.randn(2, 10)
out = layer(x)
# Linear forward:
#   input shape: torch.Size([2, 10])
#   output shape: torch.Size([2, 5])

handle.remove()
```

### 2.2 register_forward_pre_hook

```python
# forward_pre_hook: 在 forward 执行前调用
# 签名: hook(module, input) -> None or modified input

def pre_hook(module, input):
    print(f'Before {module.__class__.__name__}: input[0].mean = {input[0].mean():.4f}')

handle = layer.register_forward_pre_hook(pre_hook)
```

### 2.3 register_full_backward_hook

```python
# backward_hook: 在 backward 执行后调用
# 签名: hook(module, grad_input, grad_output) -> tuple or None

layer = nn.Linear(10, 5)

def backward_hook(module, grad_input, grad_output):
    print(f'{module.__class__.__name__} backward:')
    print(f'  grad_input: {[g.shape if g is not None else None for g in grad_input]}')
    print(f'  grad_output: {[g.shape if g is not None else None for g in grad_output]}')

    # 检测梯度异常
    for i, g in enumerate(grad_input):
        if g is not None:
            if g.norm() < 1e-7:
                print(f'  ⚠️ grad_input[{i}] 接近零!')
            if g.norm() > 1000:
                print(f'  ⚠️ grad_input[{i}] 爆炸!')

handle = layer.register_full_backward_hook(backward_hook)
```

### 2.4 register_full_backward_pre_hook

```python
# backward_pre_hook: 在 backward 执行前调用
# 签名: hook(module, grad_output) -> tuple or None

def backward_pre_hook(module, grad_output):
    print(f'Before backward of {module.__class__.__name__}')
    print(f'  grad_output: {[g.shape if g is not None else None for g in grad_output]}')

handle = layer.register_full_backward_pre_hook(backward_pre_hook)
```

---

## 三、钩子的对比总结

| 钩子类型 | 作用级别 | 执行时机 | 签名 |
|----------|----------|----------|------|
| `register_hook` | Tensor | 梯度计算后 | `hook(grad) → grad` |
| `register_forward_hook` | Module | forward 后 | `hook(m, input, output)` |
| `register_forward_pre_hook` | Module | forward 前 | `hook(m, input)` |
| `register_full_backward_hook` | Module | backward 后 | `hook(m, grad_input, grad_output)` |
| `register_full_backward_pre_hook` | Module | backward 前 | `hook(m, grad_output)` |

---

## 四、梯度消失/爆炸诊断

### 4.1 全模型梯度监控

```python
def register_gradient_monitor(model):
    """为所有有参数的层注册梯度监控"""
    handles = []

    for name, module in model.named_modules():
        if len(list(module.parameters())) > 0:
            def make_hook(module_name):
                def backward_hook(module, grad_input, grad_output):
                    for i, g in enumerate(grad_output):
                        if g is not None:
                            norm = g.norm().item()
                            if norm < 1e-7:
                                print(f'🔴 {module_name}: grad_output[{i}] 消失 (norm={norm:.2e})')
                            elif norm > 1e3:
                                print(f'🔴 {module_name}: grad_output[{i}] 爆炸 (norm={norm:.2e})')
                return backward_hook

            handle = module.register_full_backward_hook(make_hook(name))
            handles.append(handle)

    return handles

# 使用
handles = register_gradient_monitor(model)
loss.backward()
# 如果有梯度问题，会打印警告
for h in handles:
    h.remove()
```

### 4.2 梯度统计监控

```python
class GradientStats:
    def __init__(self, model):
        self.model = model
        self.stats = {}
        self.handles = []

    def register(self):
        for name, module in self.model.named_modules():
            if len(list(module.parameters())) > 0:
                def make_hook(module_name):
                    def backward_hook(module, grad_input, grad_output):
                        for i, g in enumerate(grad_output):
                            if g is not None:
                                key = f'{module_name}.grad_output[{i}]'
                                if key not in self.stats:
                                    self.stats[key] = []
                                self.stats[key].append({
                                    'norm': g.norm().item(),
                                    'mean': g.mean().item(),
                                    'std': g.std().item(),
                                    'max': g.max().item(),
                                    'min': g.min().item(),
                                })
                    return backward_hook

                handle = module.register_full_backward_hook(make_hook(name))
                self.handles.append(handle)

    def summary(self):
        for key, values in self.stats.items():
            norms = [v['norm'] for v in values]
            print(f'{key}: norm_avg={sum(norms)/len(norms):.4f}, '
                  f'norm_min={min(norms):.4f}, norm_max={max(norms):.4f}')

    def remove(self):
        for h in self.handles:
            h.remove()
```

---

## 五、detect_anomaly

### 5.1 自动检测异常

```python
with torch.autograd.detect_anomaly():
    output = model(input)
    loss = criterion(output, target)
    loss.backward()
# 如果有 NaN 或异常操作，会打印详细的错误位置

# 装饰器版本
@torch.autograd.detect_anomaly()
def train_step(data, target):
    output = model(data)
    loss = criterion(output, target)
    loss.backward()
    return loss
```

### 5.2 set_detect_anomaly

```python
# 全局设置
torch.autograd.set_detect_anomaly(True)
# ... 训练代码 ...
torch.autograd.set_detect_anomaly(False)

# 注意: 开启 detect_anomaly 会显著降低训练速度
# 只在调试时使用
```

---

## 六、常见调试场景

### 6.1 NaN 梯度排查

```python
def find_nan_gradient(model):
    """定位第一个出现 NaN 梯度的层"""
    for name, param in model.named_parameters():
        if param.grad is not None:
            if torch.isnan(param.grad).any():
                print(f'🔴 NaN gradient found in: {name}')
                return name
    print('✅ No NaN gradients found')
    return None
```

### 6.2 梯度流可视化

```python
def log_gradient_flow(model, writer, step):
    """记录每层梯度范数，用于 TensorBoard 可视化"""
    for name, param in model.named_parameters():
        if param.grad is not None:
            writer.add_scalar(f'GradFlow/{name}', param.grad.norm().item(), step)
            writer.add_scalar(f'ParamNorm/{name}', param.data.norm().item(), step)
            writer.add_scalar(f'GradParamRatio/{name}',
                            (param.grad.norm() / (param.data.norm() + 1e-8)).item(), step)
```

### 6.3 权重/梯度异常检测

```python
def check_model_health(model):
    """全面检查模型健康状态"""
    issues = []

    for name, param in model.named_parameters():
        # 权重检查
        if torch.isnan(param.data).any():
            issues.append(f'{name}: NaN in weights')
        if torch.isinf(param.data).any():
            issues.append(f'{name}: Inf in weights')

        # 梯度检查
        if param.grad is not None:
            if torch.isnan(param.grad).any():
                issues.append(f'{name}: NaN in gradients')
            if torch.isinf(param.grad).any():
                issues.append(f'{name}: Inf in gradients')

            grad_norm = param.grad.norm().item()
            param_norm = param.data.norm().item()

            if grad_norm < 1e-8:
                issues.append(f'{name}: Vanishing gradient (norm={grad_norm:.2e})')
            if grad_norm > 1e4:
                issues.append(f'{name}: Exploding gradient (norm={grad_norm:.2e})')
            if param_norm < 1e-8:
                issues.append(f'{name}: Vanishing weights (norm={param_norm:.2e})')

    if issues:
        print("⚠️ Model Health Issues:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("✅ Model is healthy")

    return issues
```

---

## 七、源码阅读指引

### torch/nn/modules/module.py

| 方法 | 关注点 |
|------|--------|
| `register_forward_hook` | hook 存储和调用逻辑 |
| `register_forward_pre_hook` | 同上 |
| `register_full_backward_hook` | 同上 |
| `__call__` | forward 前后调用 hook |

### torch/autograd/

| 文件 | 关注点 |
|------|--------|
| `anomaly_mode.py` | `detect_anomaly` 的实现 |

---

## 本日关键词

`register_hook`, `register_forward_hook`, `register_forward_pre_hook`, `register_full_backward_hook`, `register_full_backward_pre_hook`, `梯度消失`, `梯度爆炸`, `detect_anomaly`, `梯度监控`, `NaN排查`, `gradient flow`, `模型健康检查`, `handle.remove()`
