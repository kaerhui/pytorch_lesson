# Day 5：计算图构建与执行

---

## 一、计算图的基本概念

### 1.1 动态计算图 (Define-by-Run)

PyTorch 使用动态计算图，即**前向传播时实时构建计算图**，反向传播后默认释放：

```
优点:
1. 灵活: 可以使用 Python 原生控制流 (if/for/while)
2. 易调试: 可以在任何位置 print、断点
3. 动态形状: 每次前向可以构建不同的图

缺点:
1. 每次前向都要重新构建图 → 有开销
2. 无法做全局图优化 (如算子融合)
```

### 1.2 计算图的组成

```
计算图由两类节点组成:
1. Tensor 节点: 存储数据
2. Function 节点: 存储操作和梯度计算方法

关系:
  Tensor.grad_fn → 指向创建它的 Function
  Function.next_functions → 指向输入的 Function
```

---

## 二、grad_fn 链详解

### 2.1 基本示例

```python
x = torch.tensor([2.0], requires_grad=True)
y = x * 3
z = y ** 2

# z 的 grad_fn
print(z.grad_fn)           # <PowBackward0 object>
print(type(z.grad_fn))     # <class 'PowBackward0'>

# y 的 grad_fn
print(y.grad_fn)           # <MulBackward0 object>

# x 的 grad_fn
print(x.grad_fn)           # None (叶子节点没有 grad_fn)
```

### 2.2 next_functions 遍历

```python
x = torch.tensor([2.0], requires_grad=True)
y = x * 3
z = y ** 2

# z.grad_fn 的 next_functions
print(z.grad_fn.next_functions)
# ((<MulBackward0 object>, 0),)

# y.grad_fn 的 next_functions
print(y.grad_fn.next_functions)
# ((<AccumulateGrad object>, 0),)

# AccumulateGrad: 叶子节点的梯度累加器
# 它将梯度累加到 Tensor.grad 属性中
```

### 2.3 复杂计算图遍历

```python
def print_graph(grad_fn, indent=0):
    """递归打印计算图"""
    if grad_fn is None:
        print(' ' * indent + 'None (leaf)')
        return

    print(' ' * indent + f'{type(grad_fn).__name__}')
    for next_fn, _ in grad_fn.next_functions:
        print_graph(next_fn, indent + 2)

x = torch.tensor([2.0], requires_grad=True)
w = torch.tensor([3.0], requires_grad=True)
y = x * w
z = y + x
loss = z.sum()

print_graph(loss.grad_fn)
# SumBackward0
#   AddBackward0
#     MulBackward0
#       AccumulateGrad
#       AccumulateGrad
#     AccumulateGrad
```

### 2.4 多输出节点的 next_functions

```python
x = torch.tensor([2.0], requires_grad=True)
y = x * 2
z = x * 3
w = y + z

# w.grad_fn (AddBackward0) 有两个输入
print(w.grad_fn.next_functions)
# ((<MulBackward0>, 0), (<MulBackward0>, 0))

# 注意: x 被使用了两次，所以有两个 AccumulateGrad
# backward 时梯度会累加: x.grad = 2 + 3 = 5
w.backward()
print(x.grad)  # tensor([5.])
```

---

## 三、叶子节点与非叶子节点

### 3.1 定义

```python
# 叶子节点 (Leaf Tensor):
# - 直接创建的 requires_grad=True 的 Tensor
# - 或者 requires_grad=False 的 Tensor
# - is_leaf = True

# 非叶子节点 (Non-leaf Tensor):
# - 由运算产生的 Tensor
# - is_leaf = False

x = torch.tensor([2.0], requires_grad=True)  # 叶子
y = x * 2                                      # 非叶子
z = y * 3                                      # 非叶子

print(x.is_leaf)  # True
print(y.is_leaf)  # False
print(z.is_leaf)  # False
```

### 3.2 梯度保存规则

```python
x = torch.tensor([1.0], requires_grad=True)
y = x * 2
z = y * 3
z.backward()

print(x.grad)   # tensor([6.])  ← 叶子节点保存梯度
print(y.grad)   # None          ← 非叶子节点默认不保存
print(z.grad)   # None          ← 非叶子节点默认不保存

# 保留非叶子节点梯度
x = torch.tensor([1.0], requires_grad=True)
y = x * 2
y.retain_grad()  # 保留 y 的梯度
z = y * 3
z.backward()

print(y.grad)   # tensor([3.])  ← 现在保存了
```

### 3.3 detach() 的作用

```python
x = torch.tensor([2.0], requires_grad=True)
y = x * 2
z = y.detach()  # 从计算图分离

print(z.requires_grad)  # False
print(z.grad_fn)        # None

# detach 后的 Tensor 不参与反向传播
w = z * 3
w.backward()  # 只计算 z→w 的梯度，不会传到 x
# x.grad 不会被更新
```

### 3.4 detach() vs data

```python
x = torch.tensor([2.0], requires_grad=True)
y = x * 2

# detach(): 返回新 Tensor，与原 Tensor 共享数据，但脱离计算图
z = y.detach()
print(z.requires_grad)  # False

# .data: 返回底层 Tensor (不推荐使用)
w = y.data
print(w.requires_grad)  # False

# 区别:
# detach() 是安全的: 如果对 detach 的结果做就地修改，autograd 会检测到
# .data 是不安全的: 就地修改不会被检测，可能导致计算图数据不一致
# 推荐: 始终用 detach() 而非 .data
```

---

## 四、反向传播的执行流程

### 4.1 拓扑排序

```python
# backward() 的核心步骤:
# 1. 从输出 Tensor 的 grad_fn 开始
# 2. 沿 next_functions 做深度优先搜索
# 3. 拓扑排序所有 Function 节点
# 4. 按逆拓扑序执行每个 Function 的 backward
# 5. 梯度累加到叶子节点的 .grad

# 拓扑排序伪代码:
def topological_sort(grad_fn):
    visited = set()
    order = []

    def dfs(node):
        if node in visited or node is None:
            return
        visited.add(node)
        for next_fn, _ in node.next_functions:
            dfs(next_fn)
        order.append(node)

    dfs(grad_fn)
    return order  # 逆序就是执行顺序
```

### 4.2 梯度累加机制

```python
# 同一个 Tensor 被多次使用时，梯度会累加
x = torch.tensor([1.0], requires_grad=True)
y = x * 2
z = x * 3
w = y + z
w.backward()
print(x.grad)  # tensor([5.])  = 2 + 3

# 多次 backward 也会累加
x = torch.tensor([1.0], requires_grad=True)
y = x ** 2
y.backward(retain_graph=True)
print(x.grad)  # tensor([2.])

y.backward()
print(x.grad)  # tensor([4.])  = 2 + 2 (累加!)
```

---

## 五、计算图的内存管理

### 5.1 计算图的释放

```python
# 默认: backward 后释放计算图
x = torch.tensor([2.0], requires_grad=True)
y = x ** 2
z = y ** 2
z.backward()
# 此时 y 和 z 的计算图已被释放
# z.backward()  # RuntimeError!

# retain_graph=True: 保留计算图
z.backward(retain_graph=True)
z.backward()  # 可以再次调用
```

### 5.2 中间激活的内存占用

```python
# 计算图保存了所有中间结果 (用于反向传播)
# 这是训练时显存占用大的主要原因之一

# 减少内存占用的方法:
# 1. torch.no_grad(): 不构建计算图
# 2. gradient checkpointing: 只保存部分中间结果
# 3. detach(): 分离不需要梯度的部分

# Gradient Checkpointing 示例
from torch.utils.checkpoint import checkpoint

class DeepModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(100, 100) for _ in range(10)])

    def forward(self, x):
        for layer in self.layers:
            # 不保存中间激活，反向时重新计算
            x = checkpoint(layer, x, use_reentrant=False)
            x = F.relu(x)
        return x
```

---

## 六、inplace 操作与计算图

### 6.1 inplace 操作的风险

```python
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x * 2
# y.add_(1)  # ❌ RuntimeError: 在非叶子 Tensor 上做 inplace 操作

# 原因: y 的值被修改，但计算图还引用旧值
# 反向传播时需要 y 的值来计算梯度
```

### 6.2 安全的 inplace 操作

```python
# 叶子节点的 inplace 操作 (不推荐但不会报错)
x = torch.tensor([1.0], requires_grad=True)
x.add_(1)  # 可以执行，但可能导致梯度计算错误

# 推荐做法: 使用非 inplace 版本
x = x + 1  # 创建新 Tensor，不修改原 Tensor
```

---

## 七、源码阅读指引

### torch/autograd/

| 文件 | 关注点 |
|------|--------|
| `__init__.py` | `backward`, `grad` 的入口 |
| `function.py` | `Function` 基类 |
| `variable.py` | Tensor 的 `grad_fn`, `requires_grad` 属性 |
| `engine.py` | 反向传播引擎，拓扑排序和执行 |

---

## 本日关键词

`grad_fn`, `next_functions`, `AccumulateGrad`, `叶子节点`, `非叶子节点`, `is_leaf`, `retain_grad`, `detach`, `data`, `retain_graph`, `拓扑排序`, `梯度累加`, `inplace`, `gradient checkpointing`, `计算图释放`
