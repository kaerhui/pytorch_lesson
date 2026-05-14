# Day 2：Dataset 与 DataLoader 彻底精通

---

## 一、Dataset 抽象基类

### 1.1 Dataset 的本质

`torch.utils.data.Dataset` 是一个**抽象基类**，定义了数据集的接口规范。所有自定义数据集都必须继承它并实现两个方法：

```python
from torch.utils.data import Dataset

class MyDataset(Dataset):
    def __getitem__(self, index):
        """返回第 index 个样本"""
        raise NotImplementedError

    def __len__(self):
        """返回数据集大小"""
        raise NotImplementedError
```

### 1.2 Map-style Dataset（最常用）

基于索引访问的数据集，实现 `__getitem__` 和 `__len__`：

```python
from torch.utils.data import Dataset
from PIL import Image
import os

class ImageClassificationDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []

        # 遍历目录构建样本列表
        for class_name in os.listdir(root_dir):
            class_dir = os.path.join(root_dir, class_name)
            if os.path.isdir(class_dir):
                for img_name in os.listdir(class_dir):
                    self.samples.append({
                        'path': os.path.join(class_dir, img_name),
                        'label': class_name,
                    })

        # 构建标签映射
        self.class_to_idx = {
            cls: i for i, cls in enumerate(sorted(set(s['label'] for s in self.samples)))
        }

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample['path']).convert('RGB')
        label = self.class_to_idx[sample['label']]

        if self.transform:
            image = self.transform(image)

        return image, label

    def __len__(self):
        return len(self.samples)
```

### 1.3 Iterable-style Dataset

适用于**流式数据**（数据无法通过索引随机访问），实现 `__iter__`：

```python
from torch.utils.data import IterableDataset

class StreamDataset(IterableDataset):
    def __init__(self, data_source):
        self.data_source = data_source

    def __iter__(self):
        # 适用于: 数据库流、文件流、实时数据
        for item in self.data_source:
            yield self.process(item)

    def process(self, item):
        return item
```

**Map-style vs Iterable-style 对比**：

| 特性 | Map-style | Iterable-style |
|------|-----------|----------------|
| 访问方式 | 索引 `__getitem__` | 迭代 `__iter__` |
| 随机访问 | 支持 | 不支持 |
| shuffle | 支持 | 需手动实现 |
| 适用数据 | 本地文件、内存数据 | 数据库流、实时数据 |
| 分布式 | 配合 DistributedSampler | 需手动分片 |

### 1.4 常用内置 Dataset

```python
from torchvision import datasets

# MNIST
mnist = datasets.MNIST(root='./data', train=True, download=True)

# CIFAR-10 / CIFAR-100
cifar10 = datasets.CIFAR10(root='./data', train=True, download=True)

# ImageNet (需要手动下载)
imagenet = datasets.ImageNet(root='./imagenet', split='train')

# 自定义文件夹结构 (最灵活)
folder = datasets.ImageFolder(root='./data/train')
# 要求数据目录结构:
#   data/train/class1/img1.jpg
#   data/train/class1/img2.jpg
#   data/train/class2/img1.jpg
```

---

## 二、DataLoader 详解

### 2.1 DataLoader 的核心参数

```python
from torch.utils.data import DataLoader

loader = DataLoader(
    dataset,               # 数据集
    batch_size=64,         # 批大小
    shuffle=True,          # 是否打乱
    num_workers=4,         # 数据加载进程数
    pin_memory=True,       # 锁页内存
    drop_last=False,       # 是否丢弃最后不完整的 batch
    collate_fn=None,       # 自定义 batch 组装函数
    sampler=None,          # 自定义采样器
    batch_sampler=None,    # 批级采样器
    prefetch_factor=2,     # 预取因子 (num_workers > 0 时)
    persistent_workers=False, # 是否保持 worker 进程存活
    timeout=0,             # 数据获取超时时间
)
```

### 2.2 各参数详解

#### batch_size

```python
# 批大小影响:
# 1. GPU 利用率: 太小 → GPU 空闲; 太大 → OOM
# 2. 梯度估计: 太小 → 梯度噪声大; 太大 → 泛化可能差
# 3. 训练速度: 适中时最快

# 常用值:
# 图像分类: 32-256
# 目标检测: 2-16 (图像大)
# NLP: 8-32 (序列长)
```

#### shuffle

```python
# 训练集: shuffle=True (防止模型记住数据顺序)
# 验证/测试集: shuffle=False (结果可复现)

train_loader = DataLoader(train_dataset, shuffle=True)
val_loader = DataLoader(val_dataset, shuffle=False)

# 注意: 使用 sampler 时不能同时指定 shuffle
```

#### drop_last

```python
# 当数据集大小不能被 batch_size 整除时:
# drop_last=False: 最后一个 batch 可能更小 (如 batch_size=64, 最后只有 23 个)
# drop_last=True: 丢弃最后一个不完整的 batch

# BN 场景: drop_last=True 更好 (BN 对小 batch 统计不稳定)
# 精确评估: drop_last=False (不能丢弃样本)
```

---

## 三、collate_fn 深度解析

### 3.1 默认 collate_fn 的行为

```python
# 默认行为:
# 1. 将 batch 中每个样本的对应字段 stack 起来
# 2. 要求所有样本的对应字段形状一致
# 3. 数值类型 → stack 为 Tensor
# 4. 字符串类型 → 保持为 list
# 5. None 类型 → 保持为 list

# 示例:
# batch = [(img1, label1), (img2, label2), ...]
# 默认 collate 后:
# images = torch.stack([img1, img2, ...])  → shape (B, C, H, W)
# labels = torch.tensor([label1, label2, ...])  → shape (B,)
```

### 3.2 自定义 collate_fn — 变长序列

```python
from torch.nn.utils.rnn import pad_sequence

def collate_fn_variable_length(batch):
    """处理变长序列 (NLP 常见)"""
    sequences = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    lengths = torch.tensor([len(seq) for seq in sequences])

    # 按长度降序排列 (RNN 需要)
    sorted_indices = lengths.argsort(descending=True)
    sequences = [sequences[i] for i in sorted_indices]
    lengths = lengths[sorted_indices]
    labels = [labels[i] for i in sorted_indices]

    # Padding 到同一长度
    padded = pad_sequence(sequences, batch_first=True, padding_value=0)

    return padded, torch.tensor(labels), lengths
```

### 3.3 自定义 collate_fn — 字典输出

```python
def collate_fn_dict(batch):
    """处理返回字典的数据集"""
    result = {}
    for key in batch[0].keys():
        values = [item[key] for item in batch]
        if isinstance(values[0], torch.Tensor):
            result[key] = torch.stack(values)
        elif isinstance(values[0], (int, float)):
            result[key] = torch.tensor(values)
        else:
            result[key] = values
    return result
```

### 3.4 自定义 collate_fn — 混合类型

```python
def collate_fn_mixed(batch):
    """处理混合类型数据"""
    images = torch.stack([item['image'] for item in batch])
    captions = [item['caption'] for item in batch]  # 字符串保持 list
    boxes = [item['boxes'] for item in batch]        # 变长保持 list
    labels = torch.tensor([item['label'] for item in batch])
    return {'image': images, 'caption': captions, 'boxes': boxes, 'label': labels}
```

---

## 四、num_workers 多进程机制

### 4.1 工作原理

```
num_workers=0 (单进程):
  主线程: 获取数据 → 训练 → 获取数据 → 训练 → ...
  问题: GPU 等待数据加载

num_workers=N (多进程):
  Worker 1: [预取 batch 1] → [预取 batch 5] → ...
  Worker 2: [预取 batch 2] → [预取 batch 6] → ...
  Worker 3: [预取 batch 3] → [预取 batch 7] → ...
  Worker 4: [预取 batch 4] → [预取 batch 8] → ...
       ↓ Queue ↓
  主线程: 训练 batch 1 → 训练 batch 2 → 训练 batch 3 → ...
  优势: GPU 几乎不等待数据
```

### 4.2 内部实现

```
DataLoader 内部迭代器:
├── _SingleProcessDataLoaderIter (num_workers=0)
│   └── 主进程直接调用 dataset.__getitem__
│
└── _MultiProcessingDataLoaderIter (num_workers>0)
    ├── _worker_loop(): 每个 worker 进程运行此函数
    │   ├── 从 index_queue 获取索引
    │   ├── 调用 dataset.__getitem__ 获取数据
    │   └── 将数据放入 data_queue
    ├── index_queue: 主进程 → worker 的索引队列
    ├── data_queue: worker → 主进程的数据队列
    └── prefetch_factor: 每个 worker 预取的 batch 数
```

### 4.3 num_workers 设置建议

| 场景 | 建议值 | 原因 |
|------|--------|------|
| 小数据集 (内存) | 0-2 | 数据已在内存，IO 不是瓶颈 |
| 图像 (SSD) | 4-8 | 需要磁盘读取和解码 |
| 图像 (HDD) | 8-16 | HDD 更慢，需要更多 worker |
| NLP (tokenize) | 4-8 | tokenization 有 CPU 开销 |
| Windows | 0-4 | Windows 多进程开销较大 |

### 4.4 常见问题

```python
# 问题1: Windows 下 num_workers > 0 报错
# 解决: 将 DataLoader 放在 if __name__ == '__main__': 下

if __name__ == '__main__':
    loader = DataLoader(dataset, num_workers=4)

# 问题2: 内存泄漏
# 解决: 使用 persistent_workers=True (PyTorch 1.7+)
loader = DataLoader(dataset, num_workers=4, persistent_workers=True)

# 问题3: 数据顺序不一致
# 解决: 设置 worker_init_fn 保证随机种子一致
import random
import numpy as np

def worker_init_fn(worker_id):
    np.random.seed(worker_id)
    random.seed(worker_id)

loader = DataLoader(dataset, num_workers=4, worker_init_fn=worker_init_fn)
```

---

## 五、pin_memory 原理

### 5.1 什么是锁页内存 (Pinned Memory)

操作系统使用虚拟内存管理，可将内存页换出到磁盘（Pageable Memory）。锁页内存（Pinned/Page-locked Memory）被标记为**不可换出**，始终驻留在物理内存中。

```
普通内存 (Pageable):
  CPU 内存 → 可能被换出到磁盘 → GPU 不能直接 DMA 访问
  传输路径: CPU 内存 → 临时锁页缓冲区 → GPU (两次拷贝)

锁页内存 (Pinned):
  CPU 内存 → 始终在物理内存 → GPU 可以直接 DMA 访问
  传输路径: CPU 锁页内存 → GPU (一次 DMA 拷贝)
```

### 5.2 pin_memory 的工作流程

```python
# pin_memory=True 时:
loader = DataLoader(dataset, batch_size=64, pin_memory=True)

# 内部流程:
# 1. Worker 进程获取数据 (普通内存)
# 2. 主进程将数据复制到锁页内存
# 3. 返回锁页内存中的 Tensor

# 检查 Tensor 是否在锁页内存:
x = torch.randn(3, 4)
print(x.is_pinned())  # False

x_pinned = x.pin_memory()
print(x_pinned.is_pinned())  # True
```

### 5.3 non_blocking 异步传输

```python
# pin_memory + non_blocking = 异步传输
loader = DataLoader(dataset, batch_size=64, pin_memory=True)

for data, target in loader:
    # 异步传输: GPU 拷贝和 CPU 计算可以重叠
    data = data.to('cuda', non_blocking=True)
    target = target.to('cuda', non_blocking=True)

    # 等待传输完成 (PyTorch 自动在需要时同步)
    output = model(data)
```

### 5.4 性能对比

| 方案 | CPU→GPU 传输时间 | 说明 |
|------|-----------------|------|
| 普通 + blocking | ~2.5 ms | 同步传输，GPU 等待 |
| pin_memory + blocking | ~1.8 ms | 少一次拷贝 |
| pin_memory + non_blocking | ~0.3 ms (异步) | 传输与计算重叠 |

---

## 六、Sampler 采样器

### 6.1 Sampler 体系

```
Sampler (抽象基类)
├── SequentialSampler     # 顺序采样
├── RandomSampler         # 随机采样
├── SubsetRandomSampler   # 子集随机采样
├── WeightedRandomSampler # 加权随机采样
├── BatchSampler          # 批级采样
└── DistributedSampler    # 分布式采样
```

### 6.2 SequentialSampler

```python
from torch.utils.data import SequentialSampler

# 顺序采样: 0, 1, 2, ..., len-1
sampler = SequentialSampler(dataset)
loader = DataLoader(dataset, sampler=sampler)
# 等价于 shuffle=False
```

### 6.3 RandomSampler

```python
from torch.utils.data import RandomSampler

# 随机采样
sampler = RandomSampler(dataset, replacement=False)  # 不重复
# 等价于 shuffle=True

# 可重复采样 (过采样少数类)
sampler = RandomSampler(dataset, replacement=True, num_samples=1000)
```

### 6.4 WeightedRandomSampler（重点）

```python
from torch.utils.data import WeightedRandomSampler

# 场景: 类别不均衡
# 类别 0: 8000 样本, 类别 1: 1000 样本, 类别 2: 500 样本

# Step 1: 计算每个类别的权重 (逆频率)
class_counts = torch.tensor([8000, 1000, 500])
class_weights = 1.0 / class_counts  # [0.000125, 0.001, 0.002]

# Step 2: 为每个样本分配权重
labels = torch.tensor([0, 2, 1, 0, 0, ...])  # 数据集标签
sample_weights = class_weights[labels]

# Step 3: 创建采样器
sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(dataset),  # 每个 epoch 采样的总数
    replacement=True,          # 允许重复采样
)

# Step 4: 使用
loader = DataLoader(dataset, sampler=sampler, batch_size=64)
# 注意: 使用 sampler 时不能设置 shuffle=True
```

### 6.5 SubsetRandomSampler

```python
from torch.utils.data import SubsetRandomSampler

# 数据集划分 (不用 random_split)
indices = list(range(len(dataset)))
np.random.shuffle(indices)

split = int(0.8 * len(indices))
train_sampler = SubsetRandomSampler(indices[:split])
val_sampler = SubsetRandomSampler(indices[split:])

train_loader = DataLoader(dataset, sampler=train_sampler)
val_loader = DataLoader(dataset, sampler=val_sampler)
```

### 6.6 BatchSampler

```python
from torch.utils.data import BatchSampler

# 批级采样: 先采样索引，再按 batch 组织
sampler = RandomSampler(dataset)
batch_sampler = BatchSampler(sampler, batch_size=64, drop_last=True)

loader = DataLoader(dataset, batch_sampler=batch_sampler)
```

---

## 七、DataLoader 的迭代器

### 7.1 单进程迭代器

```python
# _SingleProcessDataLoaderIter
# 工作流程:
for batch in loader:
    # 1. 获取下一个 batch 的索引
    # 2. 调用 collate_fn 组装 batch
    # 3. 如果 pin_memory=True，将数据移到锁页内存
    # 4. 返回 batch
    pass
```

### 7.2 多进程迭代器

```python
# _MultiProcessingDataLoaderIter
# 工作流程:
# 1. 启动 N 个 worker 进程
# 2. 每个 worker 预取 prefetch_factor 个 batch
# 3. 主进程从 data_queue 获取已准备好的 batch
# 4. 如果 pin_memory=True，pin_memory_thread 处理锁页
# 5. 返回 batch

# 预取机制:
# prefetch_factor=2, num_workers=4
# → 最多预取 2*4=8 个 batch
```

---

## 八、DataLoader 性能优化清单

### 8.1 优化策略

| 策略 | 参数 | 效果 |
|------|------|------|
| 多进程加载 | `num_workers=4-8` | 消除 IO 瓶颈 |
| 锁页内存 | `pin_memory=True` | 加速 CPU→GPU 传输 |
| 异步传输 | `non_blocking=True` | 传输与计算重叠 |
| 预取 | `prefetch_factor=2` | 提前准备数据 |
| 持久化 worker | `persistent_workers=True` | 避免重复创建进程 |
| 图片解码优化 | DALI / jpeg4py | 更快的图像解码 |

### 8.2 完整优化示例

```python
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=8,
    pin_memory=True,
    prefetch_factor=2,
    persistent_workers=True,
    drop_last=True,
)

for data, target in train_loader:
    data = data.to('cuda', non_blocking=True)
    target = target.to('cuda', non_blocking=True)
    output = model(data)
    # ...
```

---

## 九、源码阅读指引

### torch/utils/data/dataset.py

| 类/方法 | 关注点 |
|---------|--------|
| `Dataset` | 抽象基类定义，`__getitem__` 和 `__len__` |
| `IterableDataset` | `__iter__` 接口定义 |
| `ConcatDataset` | 多数据集拼接，`cumulative_sizes` |
| `ChainDataset` | 多 IterableDataset 链接 |
| `Subset` | 数据集子集，`indices` + `dataset` |

### torch/utils/data/dataloader.py

| 类/方法 | 关注点 |
|---------|--------|
| `DataLoader.__init__` | 参数校验和默认值处理 |
| `DataLoader.__iter__` | 根据 num_workers 选择迭代器 |
| `_SingleProcessDataLoaderIter` | 单进程加载逻辑 |
| `_MultiProcessingDataLoaderIter` | 多进程加载逻辑，worker 管理 |
| `_utils/fetch.py` | `MapDatasetFetcher`，实际调用 `__getitem__` |
| `_utils/collate.py` | 默认 `collate_fn` 实现 |

---

## 本日关键词

`Dataset`, `IterableDataset`, `__getitem__`, `__len__`, `DataLoader`, `batch_size`, `shuffle`, `num_workers`, `pin_memory`, `non_blocking`, `collate_fn`, `pad_sequence`, `drop_last`, `Sampler`, `WeightedRandomSampler`, `SequentialSampler`, `RandomSampler`, `SubsetRandomSampler`, `prefetch_factor`, `persistent_workers`
