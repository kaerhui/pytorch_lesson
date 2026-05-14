# Day 1：Tensor 体系与计算图初步

---

## 一、Tensor 的本质

Tensor（张量）是 PyTorch 中最核心的数据结构，可以理解为多维数组。它是所有计算的基础，类似于 NumPy 的 ndarray，但额外支持 GPU 加速和自动求导。

### 1.1 Tensor 与标量/向量/矩阵的关系

| 名称 | 维度 | 示例 |
|------|------|------|
| 标量 (Scalar) | 0 维 | `torch.tensor(3.14)` |
| 向量 (Vector) | 1 维 | `torch.tensor([1.0, 2.0, 3.0])` |
| 矩阵 (Matrix) | 2 维 | `torch.tensor([[1, 2], [3, 4]])` |
| 张量 (Tensor) | N 维 | `torch.randn(2, 3, 4, 5)` |

### 1.2 Tensor 的创建方式

```python
import torch

# 从 Python 列表创建
a = torch.tensor([1, 2, 3], dtype=torch.float32)

# 从 NumPy 数组创建（共享内存）
import numpy as np
np_arr = np.array([1, 2, 3])
b = torch.from_numpy(np_arr)       # 共享内存
c = torch.tensor(np_arr)           # 复制数据

# 创建特殊 Tensor
zeros = torch.zeros(3, 4)          # 全零
ones = torch.ones(3, 4)            # 全一
empty = torch.empty(3, 4)          # 未初始化
rand = torch.rand(3, 4)            # 均匀分布 [0, 1)
randn = torch.randn(3, 4)          # 标准正态分布
arange = torch.arange(0, 10, 2)    # 等差序列 [0, 2, 4, 6, 8]
linspace = torch.linspace(0, 1, 5) # 等间隔 [0, 0.25, 0.5, 0.75, 1.0]
eye = torch.eye(3)                 # 单位矩阵

# 创建与已有 Tensor 同形状/类型的 Tensor
x = torch.randn(3, 4)
like_zeros = torch.zeros_like(x)
like_ones = torch.ones_like(x)
like_rand = torch.randn_like(x)
```

### 1.3 Tensor 的属性

```python
x = torch.randn(2, 3, 4)

x.shape          # torch.Size([2, 3, 4]) — 形状
x.size()         # 同上
x.dim()          # 3 — 维度数
x.numel()        # 24 — 元素总数
x.dtype          # torch.float32 — 数据类型
x.device         # cpu — 所在设备
x.requires_grad  # False — 是否需要梯度
x.is_leaf        # True — 是否为叶子节点
```

---

## 二、Tensor 存储模型：Storage + Stride + Layout

### 2.1 Storage（存储）

每个 Tensor 底层都关联一个 `Storage` 对象，它是一段**连续的一维内存**，存储了 Tensor 的所有数据。

```python
a = torch.arange(12).reshape(3, 4)
# Tensor:
# [[ 0,  1,  2,  3],
#  [ 4,  5,  6,  7],
#  [ 8,  9, 10, 11]]

print(a.storage())
# 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11  ← 一维连续存储

print(a.storage_offset())  # 0 — 在 storage 中的偏移量
print(a.storage().data_ptr())  # 内存地址
```

**关键理解**：多个 Tensor 可以共享同一个 Storage，只是通过不同的 stride 和 offset 来"看待"同一段数据。

### 2.2 Stride（步长）

Stride 描述了在**每个维度上**，移动到下一个元素需要跳过多少个 storage 位置。

```python
a = torch.arange(12).reshape(3, 4)
print(a.stride())  # (4, 1)

# 解释：
# 第 0 维（行方向）：从第 0 行到第 1 行，需要跳过 4 个 storage 元素
# 第 1 维（列方向）：从第 0 列到第 1 列，需要跳过 1 个 storage 元素

# 通过 stride 计算元素位置：
# a[i, j] 的 storage 位置 = i * stride[0] + j * stride[1] + offset
# a[1, 2] = 1 * 4 + 2 * 1 + 0 = 6  → storage[6] = 6 ✓
```

**Stride 的计算规则**（对于连续 Tensor）：

```
stride[最后一维] = 1
stride[i] = stride[i+1] * size[i+1]
```

示例：shape=(2, 3, 4) 的连续 Tensor：
- stride[2] = 1
- stride[1] = 1 × 4 = 4
- stride[0] = 4 × 3 = 12
- 所以 stride = (12, 4, 1)

### 2.3 Layout（内存布局）

| Layout | 说明 | 适用场景 |
|--------|------|----------|
| `torch.strided` | 默认，基于 stride 的密集存储 | 绝大多数场景 |
| `torch.sparse_coo` | 稀疏 COO 格式 | 高度稀疏的张量 |

```python
# 稀疏 Tensor
indices = torch.tensor([[0, 1, 2], [0, 1, 2]])  # 非零元素坐标
values = torch.tensor([1.0, 2.0, 3.0])            # 非零元素值
sparse = torch.sparse_coo_tensor(indices, values, size=(3, 3))
dense = sparse.to_dense()  # 转为密集格式
```

---

## 三、Contiguous 与非 Contiguous

### 3.1 什么是 Contiguous？

一个 Tensor 是 contiguous 的，当且仅当它的 stride 满足递推关系：

```
stride[i] = stride[i+1] * size[i+1]    (对 i = 0, 1, ..., dim-2)
stride[dim-1] = 1
```

**直觉理解**：数据在内存中按"行优先"（C 顺序）连续排列，没有"跳跃"。

### 3.2 哪些操作会产生非连续 Tensor？

| 操作 | 是否产生非连续 | 原因 |
|------|---------------|------|
| `reshape` | 否（尽量保持连续） | 可能复制数据 |
| `view` | 否（要求连续） | 不复制数据 |
| `.t()` / `.transpose()` | **是** | 只改变 stride，不移动数据 |
| `.permute()` | **是** | 同上 |
| `.expand()` | **是** | stride 中出现 0 |
| `.narrow()` | **是** | 共享存储但 offset 不同 |
| `.contiguous()` | 否 | 强制复制为连续 |

### 3.3 转置操作详解

```python
a = torch.arange(12).reshape(3, 4)
# a 的 stride = (4, 1)，storage = [0,1,2,...,11]

b = a.t()  # 转置
# b 的 shape = (4, 3)
# b 的 stride = (1, 4)  ← 交换了 stride！
# b 的 storage 与 a 完全相同（共享内存）

print(b.is_contiguous())  # False
# 因为 stride = (1, 4)，而连续条件要求 stride = (3, 1)
```

### 3.4 contiguous() 的作用

```python
c = b.contiguous()
# 1. 分配新的 storage
# 2. 按照新的 stride 顺序复制数据
# 3. 返回新的连续 Tensor
# 注意：c 与 b 不再共享内存！
```

### 3.5 为什么非连续 Tensor 不能做 view？

`view` 要求 Tensor 的数据在内存中是连续排列的，因为它只改变"看待数据的方式"而不移动数据。如果数据不是连续的，`view` 无法正确解释数据。

---

## 四、view vs reshape 详解

### 4.1 view

```python
a = torch.arange(12)
b = a.view(3, 4)

# 特点：
# 1. 不复制数据，与原 Tensor 共享 storage
# 2. 要求 Tensor 必须是 contiguous 的
# 3. 返回值始终是 view（不是 copy）
# 4. 修改 b 会影响 a（因为共享存储）

b[0, 0] = 999
print(a[0])  # tensor(999) — 同步变化
```

### 4.2 reshape

```python
a = torch.arange(12).reshape(3, 4)  # 连续，返回 view

c = torch.arange(12).reshape(3, 4).t()
d = c.reshape(-1)  # 非连续，自动 contiguous 后返回 copy

# 特点：
# 1. 尽量返回 view（不复制数据）
# 2. 如果 Tensor 非连续，自动 contiguous() 后返回（可能复制）
# 3. 返回值可能是 view 也可能是 copy，无法保证
# 4. 更安全，推荐使用
```

### 4.3 对比总结

| 特性 | view | reshape |
|------|------|---------|
| 是否复制数据 | 始终不复制 | 尽量不复制，必要时复制 |
| 对非连续 Tensor | 报错 RuntimeError | 自动 contiguous 后返回 |
| 返回值保证 | 始终是 view | 可能是 view 或 copy |
| 修改是否影响原数据 | 始终影响 | 不确定（取决于是否复制） |
| 推荐度 | 需要确保共享时用 | 一般情况优先用 |

### 4.4 实践建议

- **优先用 `reshape`**：更安全，不会报错
- **需要共享存储时用 `view`**：明确语义，确保修改同步
- **不确定时用 `reshape`**：避免因非连续导致 RuntimeError

---

## 五、dtype 数据类型

### 5.1 PyTorch 支持的数据类型

| 类型 | dtype | 字节数 | 说明 |
|------|-------|--------|------|
| 32位浮点 | `torch.float32` / `torch.float` | 4 | 默认类型 |
| 64位浮点 | `torch.float64` / `torch.double` | 8 | 高精度 |
| 16位浮点 | `torch.float16` / `torch.half` | 2 | 半精度 |
| BF16 | `torch.bfloat16` | 2 | 指数位同 FP32 |
| 8位整数 | `torch.int8` | 1 | 量化用 |
| 16位整数 | `torch.int16` / `torch.short` | 2 | |
| 32位整数 | `torch.int32` / `torch.int` | 4 | 默认整数类型 |
| 64位整数 | `torch.int64` / `torch.long` | 8 | 标签常用 |
| 布尔 | `torch.bool` | 1 | |

### 5.2 类型转换

```python
x = torch.randn(3, 4)

# 方法一：to()
x_half = x.to(torch.float16)
x_long = x.to(torch.long)

# 方法二：快捷方法
x_half = x.half()      # float16
x_float = x.float()    # float32
x_double = x.double()  # float64
x_int = x.int()        # int32
x_long = x.long()      # int64

# 方法三：type()
x_half = x.type(torch.float16)
```

### 5.3 FP16 vs BF16 详解

```
FP16 (IEEE 754 half):
  符号位: 1 bit
  指数位: 5 bit  → 表示范围约 ±65504
  尾数位: 10 bit → 精度约 3-4 位十进制

BF16 (Brain Float):
  符号位: 1 bit
  指数位: 8 bit  → 表示范围同 FP32 (约 ±3.4e38)
  尾数位: 7 bit  → 精度约 2-3 位十进制
```

| 特性 | FP16 | BF16 |
|------|------|------|
| 表示范围 | 小（容易溢出） | 与 FP32 相同 |
| 精度 | 较高 | 较低 |
| 需要 GradScaler | 是 | 否 |
| 硬件支持 | Volta+ (V100) | Ampere+ (A100) |
| 典型用途 | 混合精度训练 | 大模型训练 |

---

## 六、Device 管理

### 6.1 设备指定

```python
# 创建时指定
t_cpu = torch.tensor([1, 2, 3], device='cpu')
t_cuda = torch.tensor([1, 2, 3], device='cuda')      # 默认 cuda:0
t_cuda1 = torch.tensor([1, 2, 3], device='cuda:1')   # 指定 GPU 1

# 转移设备
t = torch.randn(3, 4)
t_cuda = t.to('cuda')           # CPU → GPU
t_cpu = t_cuda.to('cpu')        # GPU → CPU
t_cuda1 = t_cuda.to('cuda:1')   # GPU 0 → GPU 1

# 快捷方法
t_cuda = t.cuda()               # 等价于 .to('cuda')
t_cpu = t_cuda.cpu()            # 等价于 .to('cpu')
```

### 6.2 设备信息查询

```python
torch.cuda.is_available()           # CUDA 是否可用
torch.cuda.device_count()           # GPU 数量
torch.cuda.current_device()         # 当前设备编号
torch.cuda.get_device_name(0)       # GPU 名称
torch.cuda.get_device_capability(0) # 计算能力 (major, minor)
torch.cuda.memory_allocated()       # 当前已分配显存
torch.cuda.memory_reserved()        # 当前预留显存
torch.cuda.max_memory_allocated()   # 峰值已分配显存
```

### 6.3 跨设备操作规则

```python
# ❌ 不同设备的 Tensor 不能直接运算
a = torch.randn(3, device='cpu')
b = torch.randn(3, device='cuda')
# c = a + b  # RuntimeError!

# ✅ 必须先转移到同一设备
c = a.to('cuda') + b

# ✅ 模型和数据必须在同一设备
model = model.to('cuda')
data = data.to('cuda')
output = model(data)
```

### 6.4 显存管理

```python
# 清空缓存
torch.cuda.empty_cache()

# 手动管理显存
with torch.cuda.device(0):
    tensor = torch.randn(1000, 1000, device='cuda')
    # ... 使用 tensor ...
del tensor
torch.cuda.empty_cache()
```

---

## 七、动态计算图

### 7.1 Define-by-Run vs Define-and-Run

| 特性 | 动态图 (PyTorch) | 静态图 (TF 1.x) |
|------|------------------|------------------|
| 构建时机 | 前向时实时构建 | 先定义图再执行 |
| 调试 | 原生 Python 调试 | 难以调试 |
| 控制流 | 原生 if/for | 需要特殊算子 |
| 优化 | 运行时优化有限 | 编译期全局优化 |
| 灵活性 | 高 | 低 |

### 7.2 计算图的构建过程

```python
x = torch.tensor([2.0], requires_grad=True)  # 叶子节点

# 前向传播：每一步创建一个 Function 节点
y = x ** 2       # 创建 PowBackward0 节点
z = 3 * y        # 创建 MulBackward0 节点
w = z + 1        # 创建 AddBackward0 节点

# grad_fn 链
print(w.grad_fn)           # <AddBackward0>
print(w.grad_fn.next_functions)  # ((<MulBackward0>, 0), (None, 0))
```

### 7.3 requires_grad 详解

```python
# 创建时指定
x = torch.tensor([1.0, 2.0], requires_grad=True)

# 后续设置
x.requires_grad_(True)    # 就地设置
x = x.detach()            # 分离计算图
x.requires_grad = False   # 直接设置（不推荐）

# 全局控制
with torch.no_grad():     # 上下文管理器
    y = x * 2             # y.requires_grad = False

@torch.no_grad()          # 装饰器
def inference(x):
    return model(x)
```

### 7.4 backward() 工作流程

```
1. 从输出 Tensor 开始
2. 沿 grad_fn 链做拓扑排序
3. 按逆拓扑序依次执行每个 Function 的 backward
4. 梯度累加到叶子节点的 .grad 属性
5. 释放中间计算图（默认 retain_graph=False）
```

```python
x = torch.tensor([2.0], requires_grad=True)
y = x ** 3        # y = x³
z = y.sum()       # 标量化
z.backward()      # 触发反向传播

print(x.grad)     # tensor([12.]) → dz/dx = 3x² = 3*4 = 12
```

### 7.5 非标量输出的 backward

```python
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2

# 非标量需要指定 gradient 参数
gradient = torch.tensor([1.0, 1.0, 1.0])  # 等价于 .sum()
y.backward(gradient)
print(x.grad)  # tensor([2., 4., 6.]) → 2x

# 等价写法
y.sum().backward()
```

---

## 八、Tensor 的广播机制 (Broadcasting)

### 8.1 广播规则

当两个 Tensor 形状不同时，PyTorch 会自动广播：

1. 从最后一个维度开始向前比较
2. 维度大小相等，或其中一个为 1，或其中一个不存在
3. 维度为 1 的会被扩展到另一个 Tensor 对应维度的大小

```python
a = torch.randn(3, 1, 4)   # shape: (3, 1, 4)
b = torch.randn(1, 5, 4)   # shape: (1, 5, 4)
c = a + b                    # shape: (3, 5, 4)

# 广播过程：
# a: (3, 1, 4) → (3, 5, 4)  第1维从1扩展到5
# b: (1, 5, 4) → (3, 5, 4)  第0维从1扩展到3
```

### 8.2 常见广播场景

```python
# 标量 + Tensor
a = torch.randn(3, 4)
b = 2.0
c = a + b  # b 广播为 (3, 4)

# 向量 + 矩阵
a = torch.randn(3, 4)
b = torch.randn(4)      # (4,) → (1, 4) → (3, 4)
c = a + b

# 不同维度
a = torch.randn(3, 4)
b = torch.randn(3, 1)   # (3, 1) → (3, 4)
c = a + b
```

### 8.3 广播的内存效率

广播**不会实际复制数据**，而是通过 stride=0 来模拟扩展：

```python
a = torch.randn(3, 1)
b = a.expand(3, 5)  # 不复制数据
print(b.stride())    # (1, 0) ← 第1维 stride=0，表示"虚拟扩展"
```

---

## 九、Tensor 索引与切片

### 9.1 基本索引

```python
x = torch.arange(12).reshape(3, 4)

# 基本索引（与 NumPy 一致）
x[0]          # 第 0 行 → shape (4,)
x[0, :]       # 同上
x[:, 0]       # 第 0 列 → shape (3,)
x[1, 2]       # 标量 → tensor(6)
x[-1]         # 最后一行

# 切片
x[0:2]        # 前两行 → shape (2, 4)
x[:, 1:3]     # 第 1-2 列 → shape (3, 2)
x[::2]        # 每隔一行 → shape (2, 4)
```

### 9.2 高级索引

```python
# 布尔索引
mask = x > 5
x[mask]        # 返回所有大于5的元素（1维）

# 花式索引
rows = torch.tensor([0, 2])
cols = torch.tensor([1, 3])
x[rows]        # 取第0行和第2行
x[rows, cols]  # 取 (0,1) 和 (2,3) 两个元素

# torch.where
result = torch.where(x > 5, x, torch.zeros_like(x))
```

### 9.3 索引赋值

```python
x = torch.zeros(3, 4)
x[0] = 1               # 第0行全部赋1
x[:, 1] = 2            # 第1列全部赋2
x[x > 0] = -1          # 所有正数赋-1

# scatter_ (常用one-hot)
one_hot = torch.zeros(5, 3)
labels = torch.tensor([0, 2, 1, 2, 0])
one_hot.scatter_(1, labels.unsqueeze(1), 1)
```

---

## 十、常见 Tensor 操作

### 10.1 形状操作

```python
x = torch.arange(12)

# 改变形状
x.reshape(3, 4)        # 不复制
x.view(3, 4)           # 不复制（要求连续）
x.flatten()            # 展平 → (12,)
x.flatten(1)           # 从第1维开始展平
x.squeeze()            # 去除大小为1的维度
x.unsqueeze(0)         # 在第0维增加维度
x.expand(2, 12)        # 扩展（不复制）
x.repeat(2, 1)         # 重复（复制数据）
x.permute(1, 0)        # 维度重排
x.transpose(0, 1)      # 交换两个维度
```

### 10.2 数学运算

```python
# 逐元素运算
x.abs(), x.sqrt(), x.exp(), x.log()
x.sin(), x.cos(), x.tanh(), x.sigmoid()
x.pow(2), x.clamp(min=0, max=1)

# 归约运算
x.sum(), x.mean(), x.max(), x.min()
x.std(), x.var(), x.norm()
x.argmax(), x.argmin()
x.sum(dim=0), x.mean(dim=1)  # 指定维度

# 矩阵运算
A = torch.randn(3, 4)
B = torch.randn(4, 5)
C = A @ B              # 矩阵乘法
C = A.mm(B)            # 同上
D = A.T                # 转置
E = A.inverse()        # 逆矩阵（需方阵）
```

### 10.3 拼接与拆分

```python
a = torch.randn(2, 3)
b = torch.randn(2, 3)

# 拼接
torch.cat([a, b], dim=0)   # 沿行拼接 → (4, 3)
torch.cat([a, b], dim=1)   # 沿列拼接 → (2, 6)
torch.stack([a, b], dim=0) # 新增维度 → (2, 2, 3)

# 拆分
x = torch.randn(4, 6)
torch.chunk(x, 2, dim=0)   # 拆成2块 → [(2,6), (2,6)]
torch.split(x, 3, dim=1)   # 每块3列 → [(4,3), (4,3)]
```

---

## 十一、源码阅读指引

### torch/tensor.py 关键方法

| 方法 | 功能 | 源码关注点 |
|------|------|-----------|
| `to()` | 设备/类型转换 | 根据 参数决定调用 cuda/cpu/type |
| `cuda()` | 转到 GPU | 调用 torch._C._cuda |
| `contiguous()` | 确保连续 | 检查 is_contiguous，必要时复制 |
| `view()` | 改变形状 | 检查连续性，调用 as_strided |
| `backward()` | 反向传播 | 调用 torch.autograd.backward |
| `detach()` | 分离计算图 | 返回新 Tensor，grad_fn=None |

---

## 本日关键词

`Tensor`, `Storage`, `Stride`, `Layout`, `contiguous`, `view`, `reshape`, `dtype`, `float16`, `bfloat16`, `device`, `cuda`, `cpu`, `requires_grad`, `backward`, `grad_fn`, `broadcasting`, `indexing`, `no_grad`
