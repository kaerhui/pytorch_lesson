# 第1周：数据流与训练闭环

## 本周目标
写出工业级可复用的 DataLoader 和训练循环，讲清每个细节。

---

## Day 1：Tensor 体系与计算图初步

### 1.1 Tensor 存储模型

PyTorch Tensor 的底层存储由三部分构成：
- **Storage**：一段连续的一维内存，存储实际数据
- **Stride（步长）**：每个维度上移动到下一个元素需要跳过多少个 storage 位置
- **Layout**：内存布局方式（strided / sparse_coo）

```python
import torch

a = torch.arange(12).reshape(3, 4)
print(a.stride())   # (4, 1) — 行方向跳4个元素，列方向跳1个元素
print(a.storage())  # 底层一维存储
```

### 1.2 Contiguous 与非 Contiguous

转置操作（如 `.t()`、`.transpose()`）不会复制数据，只改变 stride，导致 Tensor 变为非连续：
- **contiguous**：stride 满足递推关系 `stride[i] = stride[i+1] * size[i+1]`
- **非 contiguous** 的 Tensor 不能直接做 `view`，需要先 `.contiguous()` 或用 `.reshape()`

```python
b = a.t()               # 转置，非连续
print(b.is_contiguous()) # False
c = b.contiguous()       # 复制为连续存储
print(c.is_contiguous()) # True
```

### 1.3 view vs reshape

| 特性 | view | reshape |
|------|------|---------|
| 是否复制数据 | 否（共享存储） | 尽量不复制，必要时复制 |
| 对非连续Tensor | 报错 | 自动 contiguous 后返回 |
| 返回值 | 始终是 view | 可能是 view 也可能是 copy |

**经验法则**：优先用 `reshape`，需要确保共享存储时用 `view`。

### 1.4 Device 管理

```python
# 创建时指定设备
t_cpu = torch.tensor([1, 2, 3], device='cpu')
t_cuda = torch.tensor([1, 2, 3], device='cuda:0')

# 设备转移
t_cuda = t_cpu.to('cuda')
t_cpu = t_cuda.cpu()
t_cuda = t_cpu.cuda()

# 查看设备
print(t_cuda.device)  # cuda:0
```

### 1.5 动态图执行逻辑

PyTorch 采用**动态计算图（Define-by-Run）**：
- 前向传播时实时构建计算图
- 反向传播后计算图默认被释放
- 每次前向传播构建新的计算图

```python
x = torch.tensor([2.0], requires_grad=True)
y = x ** 2
z = 3 * y + 1
z.backward()
print(x.grad)  # tensor([12.])  → dz/dx = 3 * 2x = 12
```

### 关键源码阅读
- `torch/tensor.py`：`to()`, `cuda()`, `contiguous()`, `view()` 等关键方法

---

## Day 2：Dataset 与 DataLoader 彻底精通

### 2.1 自定义 Dataset

`torch.utils.data.Dataset` 是抽象类，只需实现：
- `__getitem__(index)`：返回第 index 个样本
- `__len__()`：返回数据集大小

```python
from torch.utils.data import Dataset

class MyDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

    def __len__(self):
        return len(self.data)
```

### 2.2 IterableDataset

适用于流式数据（如从数据库/文件流读取），实现 `__iter__` 而非 `__getitem__`：

```python
from torch.utils.data import IterableDataset

class StreamDataset(IterableDataset):
    def __init__(self, data_source):
        self.data_source = data_source

    def __iter__(self):
        for item in self.data_source:
            yield process(item)
```

### 2.3 collate_fn 设计

`collate_fn` 决定如何将多个样本组装成一个 batch：
- **默认行为**：自动 stack 为 Tensor（要求所有样本形状一致）
- **自定义场景**：变长序列（NLP）、不同尺寸图像、需要特殊 padding

```python
def custom_collate(batch):
    # batch 是 list of (data, label) 元组
    data = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    # 对变长数据做 padding
    data_padded = torch.nn.utils.rnn.pad_sequence(data, batch_first=True)
    return data_padded, torch.tensor(labels)
```

### 2.4 num_workers 多进程机制

- `num_workers=0`：主进程加载数据（单进程）
- `num_workers=N`：启动 N 个子进程预取数据
- **原理**：`_MultiProcessingDataLoaderIter` 使用 `multiprocessing.Queue` 传递数据
- **建议**：设为 CPU 核心数的一半到全部，通常 4~8

### 2.5 pin_memory 原理

- **锁页内存（Pinned Memory）**：分配在非分页的物理内存中
- **优势**：GPU DMA 可以直接从锁页内存拷贝数据，速度更快
- **原理**：`pin_memory=True` 时，DataLoader 会在返回 batch 前将数据放入锁页内存
- **配合**：`.to('cuda', non_blocking=True)` 实现异步传输

### 关键源码阅读
- `torch/utils/data/dataset.py`
- `torch/utils/data/dataloader.py`：重点看 `_SingleProcessDataLoaderIter` 和 `_MultiProcessingDataLoaderIter`

---

## Day 3：数据增强与预处理

### 3.1 torchvision.transforms 组合

```python
from torchvision import transforms

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])
```

### 3.2 自定义 Transform

```python
class GaussianNoise:
    def __init__(self, mean=0.0, std=0.1):
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        return tensor + torch.randn_like(tensor) * self.std + self.mean
```

### 3.3 GPU 加速预处理（DALI 概念）

NVIDIA DALI（Data Loading Library）：
- 将数据预处理放到 GPU 上执行
- 解码、缩放、裁剪等操作在 GPU 上并行完成
- 减轻 CPU 瓶颈，特别适合图像/视频训练

### 3.4 不均衡数据重采样

```python
from torch.utils.data import WeightedRandomSampler

# 计算每个类别的权重
class_counts = [1000, 100, 50]  # 3个类别的样本数
weights = [1.0 / c for c in class_counts]
sample_weights = [weights[label] for _, label in dataset]

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

loader = DataLoader(dataset, sampler=sampler, batch_size=32)
```

### 关键源码阅读
- `torch/utils/data/sampler.py`：`RandomSampler`, `WeightedRandomSampler`

---

## Day 4：训练循环基础块

### 4.1 model.train() 与 model.eval()

| 模式 | BatchNorm | Dropout |
|------|-----------|---------|
| train() | 使用当前 batch 统计量，更新 running_mean/var | 随机丢弃神经元 |
| eval() | 使用 running_mean/var（全局统计量） | 不丢弃，全部激活 |

```python
model.train()   # 训练模式
for data, target in train_loader:
    # ... 训练代码 ...

model.eval()    # 评估模式
with torch.no_grad():
    for data, target in val_loader:
        # ... 验证代码 ...
```

### 4.2 optimizer.zero_grad() 的必要性

PyTorch 梯度默认**累加**（`grad += new_grad`），因为：
- 支持 RNN 的时间步梯度累加
- 支持多次 backward 的梯度累加（如 GAN）

如果不 `zero_grad()`，梯度会不断累加，导致训练异常。

### 4.3 loss.backward() 与梯度累加

```python
# 梯度累加技巧：模拟更大的 batch_size
accumulation_steps = 4

for i, (data, target) in enumerate(train_loader):
    output = model(data)
    loss = criterion(output, target) / accumulation_steps
    loss.backward()

    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### 关键源码阅读
- `torch/nn/modules/batchnorm.py`：`_NormBase` 的训练/推理逻辑

---

## Day 5：损失函数与度量

### 5.1 CrossEntropyLoss

`CrossEntropyLoss = LogSoftmax + NLLLoss`

```python
import torch.nn as nn

criterion = nn.CrossEntropyLoss()
# input: (N, C) 未归一化的 logits
# target: (N,) 类别索引（不需要 one-hot）
logits = torch.randn(3, 5)       # 3个样本，5类
labels = torch.tensor([0, 2, 1])
loss = criterion(logits, labels)
```

**数值稳定**：内部先做 `log_softmax`（log-sum-exp 技巧），避免直接 softmax 的数值溢出。

### 5.2 BCEWithLogitsLoss

`BCEWithLogitsLoss = Sigmoid + BCELoss`，但数值更稳定：

```python
criterion = nn.BCEWithLogitsLoss()
logits = torch.randn(4)          # 未归一化
targets = torch.tensor([1., 0., 1., 0.])
loss = criterion(logits, targets)
```

**为什么比 Sigmoid + BCELoss 更稳定？**
- 使用 log-sum-exp 技巧合并计算，避免中间 sigmoid 输出接近 0 或 1 时的 log(0) 问题

### 5.3 自定义 Loss 函数

```python
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.exp(-bce)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce
        return focal_loss.mean()
```

### 关键源码阅读
- `torch/nn/modules/loss.py`：各 loss 的 `forward` 实现

---

## Day 6：训练监控与可视化

### 6.1 TensorBoard 集成

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('runs/experiment_1')

# 记录标量
writer.add_scalar('Loss/train', loss, global_step)

# 记录权重直方图
for name, param in model.named_parameters():
    writer.add_histogram(name, param, global_step)

# 记录模型图
writer.add_graph(model, input_sample)

writer.close()
```

### 6.2 常用监控项

| 监控项 | 方法 | 频率 |
|--------|------|------|
| 训练/验证 Loss | `add_scalar` | 每 batch/epoch |
| 学习率 | `add_scalar` | 每 epoch |
| 权重/梯度直方图 | `add_histogram` | 每 N 步 |
| 梯度范数 | `add_scalar` | 每 N 步 |
| 输入图像 | `add_images` | 每 epoch |
| 模型图 | `add_graph` | 训练开始时一次 |

### 6.3 GPU 利用率观察

```bash
# 实时监控
nvidia-smi -l 1

# 查看详细信息
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
```

---

## Day 7：阶段性项目 — 分类任务闭环

### 完整流程

```
数据集构建 → 模型定义(ResNet) → 训练 → 保存checkpoint → 测试
```

### 7.1 数据集构建

使用 CIFAR-10 作为示例数据集，构建完整的 Dataset + DataLoader。

### 7.2 模型定义

使用 torchvision 预训练 ResNet18，修改最后一层适配 10 分类。

### 7.3 训练循环

完整的训练 + 验证循环，包含：
- epoch 遍历
- train/eval 切换
- 梯度清零 → 前向 → 反向 → 更新
- 指标记录与打印

### 7.4 Checkpoint 保存与加载

```python
# 保存
torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': loss,
}, 'checkpoint.pth')

# 加载
checkpoint = torch.load('checkpoint.pth')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
epoch = checkpoint['epoch']
```

### 7.5 测试评估

```python
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for data, target in test_loader:
        output = model(data)
        _, predicted = torch.max(output, 1)
        total += target.size(0)
        correct += (predicted == target).sum().item()

print(f'Accuracy: {100 * correct / total:.2f}%')
```

---

## 第1周关键词速查

`Tensor`, `stride`, `contiguous`, `view`, `reshape`, `Dataset`, `DataLoader`, `collate_fn`, `num_workers`, `pin_memory`, `sampler`, `transforms`, `Normalize`, `model.train`, `model.eval`, `BatchNorm`, `Dropout`, `zero_grad`, `backward`, `optimizer.step`, `CrossEntropyLoss`, `BCEWithLogitsLoss`, `SummaryWriter`
