# Day 3：DDP 内部通信与同步

---

## 一、Ring All-Reduce 原理

### 1.1 为什么用 Ring All-Reduce

```
朴素方法 (Parameter Server):
  所有 GPU 将梯度发送到一台服务器 → 服务器汇总 → 广播回所有 GPU
  问题: 服务器带宽瓶颈

Ring All-Reduce:
  GPU 排成环形，梯度沿环传递
  每台 GPU 只与相邻两台通信
  带宽利用率均衡，无瓶颈
```

### 1.2 Ring All-Reduce 的两个阶段

```
假设 4 块 GPU，梯度分成 4 块: A, B, C, D

阶段1: Reduce-Scatter (每台 GPU 汇总一个块)
  Step 1: GPU0→GPU1(A), GPU1→GPU2(B), GPU2→GPU3(C), GPU3→GPU0(D)
  Step 2: GPU0→GPU1(D+A), GPU1→GPU2(A+B), GPU2→GPU3(B+C), GPU3→GPU0(C+D)
  Step 3: GPU0→GPU1(C+D+A), GPU1→GPU2(D+A+B), GPU2→GPU3(A+B+C), GPU3→GPU0(B+C+D)

  结果: GPU0 拥有完整的 D 块汇总, GPU1 拥有 A 块汇总, ...

阶段2: All-Gather (将汇总结果广播到所有 GPU)
  Step 1-3: 类似反向传递，每台 GPU 将汇总好的块传给下一台

  结果: 所有 GPU 都拥有完整的汇总梯度
```

### 1.3 通信量分析

```
朴素方法: 每台 GPU 发送 N 字节 (N = 梯度总大小)
Ring All-Reduce: 每台 GPU 发送 2(N/K) × (K-1) 字节 (K = GPU 数量)
  = 2N(K-1)/K ≈ 2N (当 K 较大时)

优势: 通信量与 GPU 数量无关，带宽均衡
```

---

## 二、DDP 的梯度同步机制

### 2.1 梯度分桶 (Bucketing)

```python
model = DDP(model, bucket_cap_mb=25)  # 桶大小 25MB
```

```
为什么分桶?
- 如果等所有梯度都算完再 all-reduce → 通信和计算无法重叠
- 分桶后: 一个桶的梯度算完就立即 all-reduce
- 与后续层的反向计算重叠执行

桶的构建:
1. 将参数按逆序分组 (反向传播先算后面的层)
2. 每个桶约 bucket_cap_mb 大小
3. 反向传播时按桶触发 all-reduce

反向传播顺序: layer4 → layer3 → layer2 → layer1
All-Reduce 顺序: layer4 的桶先就绪 → 先 all-reduce
```

### 2.2 梯度同步的时机

```
DDP 在 backward 中的工作流程:

1. 前向传播: 记录每个参数的 autograd_hook
2. 反向传播:
   a. 某个参数的梯度计算完成
   b. 触发 autograd_hook
   c. 将梯度放入对应的桶
   d. 如果桶满了 → 触发异步 all-reduce
   e. all-reduce 与后续层的反向计算重叠
3. 所有桶的 all-reduce 完成
4. 梯度平均 (除以 world_size)
5. optimizer.step() 使用同步后的梯度
```

### 2.3 bucket_cap_mb 的影响

| bucket_cap_mb | 通信次数 | 通信/计算重叠 | 适用场景 |
|---------------|----------|-------------|----------|
| 小 (1-5) | 多 | 重叠好但通信开销大 | 小模型 |
| 中 (25) | 适中 | 平衡 | 通用 |
| 大 (100+) | 少 | 重叠差但通信效率高 | 大模型 |

---

## 三、no_sync 上下文

### 3.1 基本用法

```python
# no_sync: 在上下文中禁用梯度同步
with model.no_sync():
    for data, target in mini_batches:
        output = model(data)
        loss = criterion(output, target) / num_mini_batches
        loss.backward()
        # 梯度只在本地累积，不做 all-reduce

# 退出 no_sync 后，下一个 backward 会触发 all-reduce
output = model(data)
loss = criterion(output, target) / num_mini_batches
loss.backward()  # 触发 all-reduce，同步所有累积的梯度
optimizer.step()
optimizer.zero_grad()
```

### 3.2 用 no_sync 实现梯度累加

```python
accumulation_steps = 4

for i, (data, target) in enumerate(train_loader):
    if i % accumulation_steps == 0:
        # 第一个 step 正常同步
        output = model(data)
    else:
        # 后续 step 不同步
        with model.no_sync():
            output = model(data)

    loss = criterion(output, target) / accumulation_steps
    loss.backward()

    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

---

## 四、DDP 的参数同步

### 4.1 初始参数同步

```python
# DDP 在 __init__ 时会自动:
# 1. 将 rank 0 的参数 broadcast 到所有进程
# 2. 确保所有进程的初始参数一致

# 如果在 DDP 包装后修改参数，需要手动同步
model = DDP(model, ...)

# ❌ 只在当前进程修改
model.module.fc.weight.data = new_weight  # 只在当前进程生效

# ✅ 手动同步
dist.broadcast(model.module.fc.weight.data, src=0)
```

### 4.2 Buffer 同步

```python
# BN 的 running_mean/running_var 是 buffer
# DDP 默认会同步 buffer

model = DDP(model, broadcast_buffers=True)  # 默认 True

# 如果不需要同步 buffer (如 SyncBatchNorm 已处理)
model = DDP(model, broadcast_buffers=False)
```

---

## 五、SyncBatchNorm

### 5.1 为什么需要 SyncBatchNorm

```
普通 BatchNorm: 使用当前 GPU 的 batch 统计量
  batch_size=32, 4卡 → 每卡只有 8 个样本
  8 个样本的统计量不稳定!

SyncBatchNorm: 使用所有 GPU 的 batch 统计量
  等效 batch_size = 32 × 4 = 128
  统计量更稳定!
```

### 5.2 使用方式

```python
# 方法1: 转换现有模型
model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
# 将所有 BatchNorm2d 转为 SyncBatchNorm

# 方法2: 手动指定
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.SyncBatchNorm(64)  # 直接使用
```

### 5.3 SyncBatchNorm 的通信

```
SyncBatchNorm 在前向传播时:
1. 计算本地 batch 的 mean 和 var
2. All-Reduce 汇总所有 GPU 的 mean 和 var
3. 计算全局 mean 和 var
4. 使用全局统计量做归一化
```

---

## 六、分布式通信原语

### 6.1 常用通信操作

```python
import torch.distributed as dist

# Broadcast: 从 src 广播到所有进程
dist.broadcast(tensor, src=0)

# All-Reduce: 所有进程的 tensor 汇总后广播
dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

# Reduce: 汇总到 dst 进程
dist.reduce(tensor, dst=0, op=dist.ReduceOp.SUM)

# All-Gather: 收集所有进程的 tensor
tensor_list = [torch.zeros_like(tensor) for _ in range(world_size)]
dist.all_gather(tensor_list, tensor)

# Scatter: 从 src 分发到所有进程
tensor_list = [torch.randn(10) for _ in range(world_size)]
tensor = torch.zeros(10)
dist.scatter(tensor, tensor_list, src=0)

# Reduce-Scatter: 汇总后分发
dist.reduce_scatter(output, input_list)

# Send/Recv: 点对点通信
dist.send(tensor, dst=1)
dist.recv(tensor, src=0)
```

---

## 七、源码阅读指引

### torch/nn/parallel/distributed.py

| 方法 | 关注点 |
|------|--------|
| `__init__` | 参数同步、桶构建、hook 注册 |
| `forward` | 记录 autograd_hook |
| `_sync_params` | 初始参数 broadcast |
| `no_sync` | 禁用梯度同步的上下文管理器 |

### torch/distributed/

| 文件 | 关注点 |
|------|--------|
| `distributed_c10d.py` | 通信原语 (all_reduce, broadcast 等) |
| `rendezvous.py` | 进程组初始化 |

---

## 本日关键词

`Ring All-Reduce`, `Reduce-Scatter`, `All-Gather`, `bucket_cap_mb`, `梯度分桶`, `no_sync`, `梯度累加`, `broadcast_buffers`, `SyncBatchNorm`, `convert_sync_batchnorm`, `dist.all_reduce`, `dist.broadcast`, `dist.all_gather`, `通信原语`, `通信计算重叠`
