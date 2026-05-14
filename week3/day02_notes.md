# Day 2：分布式训练基础

---

## 一、分布式训练概述

### 1.1 为什么需要分布式训练

| 问题 | 解决方案 |
|------|----------|
| 模型太大，单卡放不下 | 模型并行 (Tensor/Pipeline Parallelism) |
| 数据太多，训练太慢 | 数据并行 (Data Parallelism) |
| batch_size 太小，GPU 利用率低 | 数据并行 |

### 1.2 并行方式分类

```
分布式训练
├── 数据并行 (Data Parallelism)
│   ├── DataParallel (DP)
│   └── DistributedDataParallel (DDP)
├── 模型并行 (Model Parallelism)
│   ├── Tensor Parallelism (张量并行)
│   └── Pipeline Parallelism (流水线并行)
└── 混合并行 (3D Parallelism)
    └── DP + TP + PP
```

---

## 二、DataParallel (DP)

### 2.1 基本使用

```python
import torch.nn as nn

model = MyModel()
model = nn.DataParallel(model, device_ids=[0, 1, 2, 3])
# 自动将模型复制到 4 块 GPU

output = model(data)
# 自动: split → 各GPU前向 → gather → loss → scatter → 各GPU反向 → gather梯度
```

### 2.2 DP 的工作流程

```
前向传播:
  1. GPU:0 将 input split 成 4 份
  2. 分别发送到 GPU:0,1,2,3
  3. 各 GPU 独立前向传播
  4. 输出 gather 回 GPU:0

反向传播:
  1. GPU:0 计算 loss
  2. 梯度 scatter 到各 GPU
  3. 各 GPU 独立反向传播
  4. 梯度 gather 回 GPU:0
  5. GPU:0 更新参数
  6. 参数 broadcast 到各 GPU
```

### 2.3 DP 的问题

| 问题 | 原因 |
|------|------|
| GPU:0 负载不均衡 | gather/scatter/broadcast 都在 GPU:0 |
| GIL 限制 | 多线程而非多进程 |
| 通信效率低 | 每步都需要 broadcast |
| 扩展性差 | 超过 4-8 卡效率急剧下降 |

---

## 三、DistributedDataParallel (DDP)

### 3.1 基本使用

```python
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def main(rank, world_size):
    # 1. 初始化进程组
    dist.init_process_group(
        backend='nccl',
        init_method='tcp://localhost:12345',
        world_size=world_size,
        rank=rank,
    )

    # 2. 设置设备
    torch.cuda.set_device(rank)
    device = torch.device(f'cuda:{rank}')

    # 3. 创建模型并包装
    model = MyModel().to(device)
    model = nn.parallel.DistributedDataParallel(
        model,
        device_ids=[rank],
        output_device=rank,
    )

    # 4. 创建 DataLoader (使用 DistributedSampler)
    from torch.utils.data import DistributedSampler
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    loader = DataLoader(dataset, batch_size=64, sampler=sampler)

    # 5. 训练
    for epoch in range(num_epochs):
        sampler.set_epoch(epoch)  # 每个 epoch 设置，确保 shuffle 不同
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # 6. 清理
    dist.destroy_process_group()

# 启动
world_size = 4
mp.spawn(main, args=(world_size,), nprocs=world_size, join=True)
```

### 3.2 使用 torchrun 启动 (推荐)

```bash
# torchrun 自动设置环境变量
torchrun --nproc_per_node=4 train.py

# 多节点
torchrun --nnodes=2 --nproc_per_node=4 --master_addr=192.168.1.1 --master_port=12345 train.py
```

```python
# train.py 中获取分布式信息
import os

rank = int(os.environ['RANK'])           # 全局 rank
local_rank = int(os.environ['LOCAL_RANK']) # 本节点 rank
world_size = int(os.environ['WORLD_SIZE']) # 总进程数

dist.init_process_group(backend='nccl')
torch.cuda.set_device(local_rank)
```

### 3.3 DDP vs DP 对比

| 特性 | DP | DDP |
|------|----|----|
| 进程模型 | 多线程 | 多进程 |
| GIL 影响 | 有 | 无 |
| 通信方式 | Broadcast | Ring All-Reduce |
| 负载均衡 | GPU:0 瓶颈 | 均衡 |
| 扩展性 | 4-8 卡 | 数十到数百卡 |
| 通信效率 | 低 | 高 |
| 代码复杂度 | 简单 | 稍复杂 |
| 推荐 | ❌ 不推荐 | ✅ 推荐 |

---

## 四、进程组初始化

### 4.1 init_process_group 参数

```python
dist.init_process_group(
    backend='nccl',           # 通信后端
    init_method='env://',     # 初始化方式
    timeout=datetime.timedelta(seconds=1800),  # 超时
    world_size=4,             # 总进程数
    rank=0,                   # 当前进程编号
    group_name='',            # 进程组名
)
```

### 4.2 通信后端选择

| 后端 | 适用场景 | 特点 |
|------|----------|------|
| `nccl` | GPU 训练 | 最快，GPU Direct RDMA |
| `gloo` | CPU 训练 | 跨平台，CPU 集合通信 |
| `mpi` | HPC 集群 | 需要 MPI 库 |

### 4.3 init_method 三种方式

```python
# 方式1: 环境变量 (推荐)
dist.init_process_group(backend='nccl', init_method='env://')
# 需要设置: MASTER_ADDR, MASTER_PORT, RANK, WORLD_SIZE

# 方式2: TCP
dist.init_process_group(backend='nccl', init_method='tcp://192.168.1.1:12345')

# 方式3: 文件共享
dist.init_process_group(backend='nccl', init_method='file:///tmp/shared_file')
```

---

## 五、DistributedSampler

### 5.1 工作原理

```python
from torch.utils.data import DistributedSampler

sampler = DistributedSampler(
    dataset,
    num_replicas=world_size,  # 总进程数
    rank=rank,                # 当前进程编号
    shuffle=True,             # 是否打乱
    seed=0,                   # 随机种子
    drop_last=False,          # 是否丢弃不完整部分
)

# 工作原理:
# 1. 将数据集索引均匀分配给各进程
# 2. 每个进程获取不同的数据子集
# 3. set_epoch(epoch) 确保每个 epoch 的 shuffle 不同
```

### 5.2 为什么需要 set_epoch

```python
# ❌ 不调用 set_epoch: 每个 epoch 看到的数据顺序相同
for epoch in range(num_epochs):
    for data, target in loader:
        # 每个 epoch 数据顺序一样!

# ✅ 调用 set_epoch: 每个 epoch shuffle 不同
for epoch in range(num_epochs):
    sampler.set_epoch(epoch)  # 必须调用!
    for data, target in loader:
        # 每个 epoch 数据顺序不同
```

---

## 六、分布式训练的 Checkpoint

### 6.1 保存 (只在 rank 0 保存)

```python
if rank == 0:
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.module.state_dict(),  # 注意 .module
        'optimizer_state_dict': optimizer.state_dict(),
    }, 'checkpoint.pth')
```

### 6.2 加载

```python
# 所有 rank 都加载
checkpoint = torch.load('checkpoint.pth', map_location=f'cuda:{rank}')
model.module.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
```

---

## 七、源码阅读指引

### torch/nn/parallel/

| 文件 | 关注点 |
|------|--------|
| `distributed.py` | DDP 的 `__init__`, `forward`, `_sync_params` |
| `data_parallel.py` | DP 的实现 (不推荐使用) |

### torch/utils/data/distributed.py

| 类 | 关注点 |
|----|--------|
| `DistributedSampler` | `__iter__`, `set_epoch` |

---

## 本日关键词

`DataParallel`, `DistributedDataParallel`, `DDP`, `init_process_group`, `nccl`, `gloo`, `torchrun`, `DistributedSampler`, `set_epoch`, `rank`, `local_rank`, `world_size`, `Ring All-Reduce`, `GIL`, `model.module`, `mp.spawn`
