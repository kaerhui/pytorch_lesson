# Day 1：nn.Module 注册机制

---

## 一、nn.Module 的核心地位

`nn.Module` 是 PyTorch 中所有神经网络模块的基类，它提供了：
- 参数注册与管理
- 子模块嵌套
- 前向传播接口
- 模型序列化/反序列化
- 设备转移
- 训练/推理模式切换

```python
import torch
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()   # 必须调用父类初始化
        # 在此注册参数和子模块

    def forward(self, x):    # 必须实现 forward
        return x
```

---

## 二、__setattr__ 拦截机制

### 2.1 核心原理

`nn.Module` 重写了 `__setattr__`，当你执行 `self.xxx = value` 时，根据 value 的类型自动分类存储：

```python
# nn.Module.__setattr__ 的简化逻辑
def __setattr__(self, name, value):
    if isinstance(value, nn.Parameter):
        self._parameters[name] = value        # → 参数字典
    elif isinstance(value, nn.Module):
        self._modules[name] = value           # → 子模块字典
    elif isinstance(value, torch.Tensor) and not isinstance(value, nn.Parameter):
        # 注意: 普通 Tensor 不会自动进入 _buffers
        # 需要 register_buffer 手动注册
        object.__setattr__(self, name, value)  # → 普通属性
    else:
        object.__setattr__(self, name, value)  # → 普通属性
```

### 2.2 四种属性类型

```python
class DemoModule(nn.Module):
    def __init__(self):
        super().__init__()

        # 1. Parameter → _parameters (可学习参数)
        self.weight = nn.Parameter(torch.randn(10, 5))

        # 2. Module → _modules (子模块)
        self.linear = nn.Linear(5, 3)

        # 3. Buffer → _buffers (非学习张量, 需手动注册)
        self.register_buffer('running_mean', torch.zeros(10))
        self.register_buffer('mask', torch.ones(10), persistent=False)

        # 4. 普通属性 → 正常属性
        self.some_value = 42
        self.some_list = [1, 2, 3]
```

### 2.3 __getattr__ 拦截

```python
# nn.Module.__getattr__ 的简化逻辑
def __getattr__(self, name):
    if '_parameters' in self.__dict__:
        params = self.__dict__['_parameters']
        if name in params:
            return params[name]

    if '_buffers' in self.__dict__:
        buffers = self.__dict__['_buffers']
        if name in buffers:
            return buffers[name]

    if '_modules' in self.__dict__:
        modules = self.__dict__['_modules']
        if name in modules:
            return modules[name]

    raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

# 这就是为什么 self.linear = nn.Linear(5, 3) 后可以直接 self.linear 访问
```

---

## 三、三大核心字典

### 3.1 _parameters（参数字典）

```python
class MyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(10, 5))
        self.bias = nn.Parameter(torch.randn(10))

layer = MyLayer()
print(layer._parameters)
# OrderedDict([
#   ('weight', Parameter containing: tensor([...], requires_grad=True)),
#   ('bias', Parameter containing: tensor([...], requires_grad=True)),
# ])
```

### 3.2 _modules（子模块字典）

```python
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(10, 5)
        self.activation = nn.ReLU()
        self.decoder = nn.Linear(5, 2)

model = MyModel()
print(model._modules)
# OrderedDict([
#   ('encoder', Linear(10, 5)),
#   ('activation', ReLU()),
#   ('decoder', Linear(5, 2)),
# ])
```

### 3.3 _buffers（缓冲区字典）

```python
class MyBN(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('running_mean', torch.zeros(10))
        self.register_buffer('running_var', torch.ones(10))
        self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))

bn = MyBN()
print(bn._buffers)
# OrderedDict([
#   ('running_mean', tensor([0., 0., ...])),
#   ('running_var', tensor([1., 1., ...])),
#   ('num_batches_tracked', tensor(0)),
# ])
```

---

## 四、register_buffer vs register_parameter

### 4.1 详细对比

| 特性 | register_parameter | register_buffer |
|------|-------------------|-----------------|
| 是否参与梯度计算 | 是 (requires_grad=True) | 否 (requires_grad=False) |
| 是否出现在 state_dict | 是 | 是 (persistent=True 时) |
| 是否出现在 parameters() | 是 | 否 |
| 是否出现在 buffers() | 否 | 是 |
| requires_grad 默认值 | True | False |
| 典型用途 | 可学习权重、偏置 | BN 统计量、mask、位置编码 |

### 4.2 register_buffer 的 persistent 参数

```python
# persistent=True (默认): 出现在 state_dict 中
self.register_buffer('running_mean', torch.zeros(10), persistent=True)

# persistent=False: 不出现在 state_dict 中
self.register_buffer('attention_mask', torch.ones(10), persistent=False)

# 使用场景:
# persistent=True:  需要保存/加载的量 (如 BN 的 running 值)
# persistent=False: 每次前向时重新计算的量 (如 mask)
```

### 4.3 为什么普通 Tensor 不自动注册？

```python
class BadExample(nn.Module):
    def __init__(self):
        super().__init__()
        self.my_tensor = torch.randn(10, 5)  # 普通属性，不会被管理
        # 问题:
        # 1. 不出现在 state_dict → 保存/加载时丢失
        # 2. model.to('cuda') 不会转移它 → 设备不一致
        # 3. model.float() 不会转换它 → 类型不一致

# 正确做法:
class GoodExample(nn.Module):
    def __init__(self):
        super().__init__()
        # 如果需要保存: register_buffer
        self.register_buffer('my_tensor', torch.randn(10, 5))
        # 如果需要学习: nn.Parameter
        self.my_param = nn.Parameter(torch.randn(10, 5))
        # 如果不需要保存也不需要学习: register_buffer + persistent=False
        self.register_buffer('my_temp', torch.randn(10, 5), persistent=False)
```

---

## 五、nn.Parameter 详解

### 5.1 Parameter 的本质

```python
class nn.Parameter(torch.Tensor):
    """nn.Parameter 是 Tensor 的子类"""
    def __new__(cls, data=None, requires_grad=True):
        # 1. 将 data 转为 Tensor
        # 2. 默认 requires_grad=True
        # 3. 标记为叶子节点
        ...

    def __repr__(self):
        return f'Parameter containing:\n{super().__repr__()}'
```

### 5.2 Parameter vs Tensor

```python
# nn.Parameter
p = nn.Parameter(torch.randn(3, 4))
print(type(p))           # <class 'torch.nn.parameter.Parameter'>
print(p.requires_grad)   # True (默认)
print(p.is_leaf)         # True

# 普通 Tensor
t = torch.randn(3, 4)
print(type(t))           # <class 'torch.Tensor'>
print(t.requires_grad)   # False (默认)

# Parameter 赋值给 Module 时自动注册
class MyModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(3, 4))  # 自动进入 _parameters

# 重新赋值 Parameter
self.weight = nn.Parameter(torch.randn(3, 4))  # 替换原有参数
self.weight.data = torch.randn(3, 4)            # 只改数据，不替换参数对象
```

---

## 六、遍历方法详解

### 6.1 children() vs modules()

```python
model = nn.Sequential(
    nn.Linear(10, 5),   # child 0
    nn.Sequential(       # child 1
        nn.Linear(5, 3),
        nn.ReLU(),
    ),
    nn.Linear(3, 2),    # child 2
)

# children(): 只返回直接子模块 (一层)
for child in model.children():
    print(child)
# Linear(10, 5)
# Sequential(...)   ← 不会展开
# Linear(3, 2)

# modules(): 递归返回所有模块 (包括自身)
for module in model.modules():
    print(type(module).__name__)
# Sequential
# Linear
# Sequential
# Linear
# ReLU
# Linear
```

### 6.2 named_children() vs named_modules()

```python
# named_children(): 带名字的直接子模块
for name, child in model.named_children():
    print(f'{name}: {child}')

# named_modules(): 带路径的递归所有模块
for name, module in model.named_modules():
    print(f'{name}: {type(module).__name__}')
# '': Sequential
# '0': Linear
# '1': Sequential
# '1.0': Linear
# '1.1': ReLU
# '2': Linear
```

### 6.3 parameters() vs named_parameters()

```python
# parameters(): 所有参数 (递归)
for param in model.parameters():
    print(param.shape)

# named_parameters(): 带名字的参数
for name, param in model.named_parameters():
    print(f'{name}: {param.shape}')
# 0.weight: torch.Size([5, 10])
# 0.bias: torch.Size([5])
# 1.0.weight: torch.Size([3, 5])
# 1.0.bias: torch.Size([3])
# 2.weight: torch.Size([2, 3])
# 2.bias: torch.Size([2])
```

### 6.4 buffers() vs named_buffers()

```python
# buffers(): 所有 buffer (递归)
for buf in model.buffers():
    print(buf.shape)

# named_buffers(): 带名字的 buffer
for name, buf in model.named_buffers():
    print(f'{name}: {buf.shape}')
```

---

## 七、nn.Sequential 与 nn.ModuleList

### 7.1 nn.Sequential

```python
# 自动执行前向传播 (按顺序)
model = nn.Sequential(
    nn.Conv2d(3, 64, 3, padding=1),
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.MaxPool2d(2),
)

# 等价于:
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, 3, padding=1)
        self.bn = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        return x

# OrderedDict 版本 (可命名)
from collections import OrderedDict
model = nn.Sequential(OrderedDict([
    ('conv', nn.Conv2d(3, 64, 3, padding=1)),
    ('bn', nn.BatchNorm2d(64)),
    ('relu', nn.ReLU()),
]))
```

### 7.2 nn.ModuleList

```python
# 用于需要迭代/索引的场景 (不自动执行前向)
layers = nn.ModuleList([
    nn.Linear(10, 10) for _ in range(5)
])

class DeepNet(nn.Module):
    def __init__(self, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(10, 10) for _ in range(num_layers)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
            x = torch.relu(x)
        return x

# ModuleList 支持 append, extend, insert
self.layers.append(nn.Linear(10, 10))
self.layers.extend([nn.Linear(10, 10), nn.Linear(10, 10)])
```

### 7.3 nn.ModuleDict

```python
# 用字典管理子模块
choices = nn.ModuleDict({
    'conv': nn.Conv2d(3, 64, 3),
    'pool': nn.MaxPool2d(2),
})

class DynamicNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.choices = nn.ModuleDict({
            'conv5x5': nn.Conv2d(3, 64, 5, padding=2),
            'conv3x3': nn.Conv2d(3, 64, 3, padding=1),
        })

    def forward(self, x, choice='conv3x3'):
        x = self.choices[choice](x)
        return x
```

---

## 八、apply() 方法

### 8.1 递归应用函数

```python
# apply() 对所有子模块递归执行一个函数
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

model.apply(init_weights)

# 其他常见用法:
# 1. 冻结特定层
def freeze_bn(m):
    if isinstance(m, nn.BatchNorm2d):
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
model.apply(freeze_bn)

# 2. 统计参数量
def count_params(m):
    for name, p in m.named_parameters():
        print(f'{m.__class__.__name__}.{name}: {p.numel()}')
model.apply(count_params)
```

---

## 九、源码阅读指引

### torch/nn/modules/module.py 关键方法

| 方法 | 行数范围 | 关注点 |
|------|----------|--------|
| `__init__` | 初始化 | `_parameters`, `_modules`, `_buffers` 的创建 |
| `__setattr__` | 属性设置 | 类型判断和自动注册逻辑 |
| `__getattr__` | 属性获取 | 从三大字典中查找 |
| `__delattr__` | 属性删除 | 从对应字典中移除 |
| `register_buffer` | buffer注册 | persistent 参数处理 |
| `register_parameter` | parameter注册 | 替换逻辑 |
| `add_module` | 子模块添加 | 名称校验和注册 |
| `children` / `modules` | 遍历 | 递归 vs 非递归 |
| `apply` | 递归应用 | 深度优先遍历 |
| `to` | 设备转移 | 递归调用 `_apply` |
| `train` / `eval` | 模式切换 | 递归设置 `self.training` |

---

## 本日关键词

`nn.Module`, `__setattr__`, `__getattr__`, `_parameters`, `_modules`, `_buffers`, `nn.Parameter`, `register_buffer`, `register_parameter`, `persistent`, `children`, `modules`, `named_parameters`, `named_buffers`, `nn.Sequential`, `nn.ModuleList`, `nn.ModuleDict`, `apply`, `add_module`
