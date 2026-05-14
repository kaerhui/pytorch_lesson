# 第3周：模型优化、分布式与工程化

## 本周目标
具备多卡训练、混合精度、剪枝量化的实战经验，直接命中岗位"模型压缩、加速"要求。

---

## Day 1：混合精度训练

### 1.1 torch.cuda.amp 使用

混合精度训练核心思想：**前向用 FP16 加速，反向用 FP32 保精度**。

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for data, target in train_loader:
    optimizer.zero_grad()

    with autocast():
        output = model(data)
        loss = criterion(output, target)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

### 1.2 GradScaler 防止梯度下溢

FP16 的表示范围有限，小梯度可能下溢为 0。GradScaler 的工作流程：
1. `scaler.scale(loss)`：将 loss 乘以一个大的缩放因子
2. `scaler.scale(loss).backward()`：反向传播时梯度也被放大
3. `scaler.step(optimizer)`：将梯度缩小回原始尺度，再执行 optimizer.step
4. `scaler.update()`：根据是否出现 inf/nan 调整缩放因子

### 1.3 FP16 vs BF16

| 特性 | FP16 | BF16 |
|------|------|------|
| 指数位 | 5 bit | 8 bit |
| 尾数位 | 10 bit | 7 bit |
| 表示范围 | 较小（容易溢出） | 与 FP32 相同 |
| 精度 | 较高 | 较低 |
| GradScaler | 需要 | 不需要 |
| 硬件要求 | Volta+ | A100+ (Ampere+) |

### 关键源码阅读
- `torch/cuda/amp/autocast_mode.py`
- `torch/cuda/amp/grad_scaler.py`

---

## Day 2：分布式训练基础

### 2.1 DataParallel (DP)

```python
model = nn.DataParallel(model, device_ids=[0, 1, 2, 3])
```

**工作原理**：
1. 前向：将 input split 到各 GPU，各 GPU 独立前向
2. 输出 gather 回 GPU:0
3. 反向：梯度在 GPU:0 汇总，再 broadcast 回各 GPU

**缺点**：
- GPU:0 负载不均衡（gather + loss 计算）
- GIL 限制（多线程非多进程）
- 通信效率低

### 2.2 DistributedDataParallel (DDP)

```python
import torch.distributed as dist

dist.init_process_group(backend='nccl', init_method='env://')
model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
```

**核心优势**：
- **多进程**：每个 GPU 一个进程，无 GIL 限制
- **Ring-AllReduce**：梯度通信效率高，带宽利用率均衡
- **Overlap**：反向传播与梯度同步重叠执行

### 2.3 进程组初始化

```python
dist.init_process_group(
    backend='nccl',       # GPU 用 nccl, CPU 用 gloo
    init_method='env://', # 或 'tcp://host:port', 'file://path'
    world_size=4,         # 总进程数
    rank=0,               # 当前进程编号
)
```

### 关键源码阅读
- `torch/nn/parallel/distributed.py`：`DistributedDataParallel` 的构造与 forward

---

## Day 3：DDP 内部通信与同步

### 3.1 反向传播中 all-reduce 梯度的时机

DDP 在反向传播时，**每个参数的梯度就绪后立即触发 all-reduce**：
- 与后续层的反向计算**重叠**执行
- 不需要等所有梯度都算完再通信

### 3.2 Reduction 方式

```python
model = DDP(model, bucket_cap_mb=25)  # 梯度分桶大小
```

- **Bucket**：将参数梯度分成多个桶，每个桶准备好后触发 all-reduce
- `bucket_cap_mb`：桶大小，影响通信/计算重叠效率

### 3.3 no_sync 上下文

```python
with model.no_sync():
    # 这几个 step 的梯度只在本地累积，不做 all-reduce
    for data, target in mini_batches:
        loss = model(data)
        loss.backward()

# 下一个 step 会触发 all-reduce 同步所有累积的梯度
loss = model(data)
loss.backward()
optimizer.step()
```

### 关键源码阅读
- `torch/nn/parallel/distributed.py`：`_sync_params`, reducer 部分

---

## Day 4：模型压缩 — 量化

### 4.1 量化基本概念

| 概念 | 说明 |
|------|------|
| 对称量化 | zero_point=0，量化范围 [-max, max] |
| 非对称量化 | zero_point≠0，量化范围 [min, max] |
| per-tensor | 整个 Tensor 用同一组 scale/zero_point |
| per-channel | 每个 channel 独立的 scale/zero_point |

### 4.2 三种量化方式

**动态量化（最简单）**：
```python
model_dynamic = torch.quantization.quantize_dynamic(
    model, {nn.Linear}, dtype=torch.qint8
)
```

**静态量化（需要校准）**：
```python
model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
torch.quantization.prepare(model, inplace=True)
# 校准：用代表数据跑几个 batch
with torch.no_grad():
    for data, _ in calib_loader:
        model(data)
torch.quantization.convert(model, inplace=True)
```

**量化感知训练（QAT）**：
```python
model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
torch.quantization.prepare_qat(model, inplace=True)
# 正常训练
for epoch in range(num_epochs):
    train(model, train_loader, optimizer, criterion)
torch.quantization.convert(model, inplace=True)
```

### 4.3 fuse_modules

将 Conv+BN+ReLU 融合为单一算子，减少内存访问和计算量：
```python
torch.quantization.fuse_modules(model, [['conv', 'bn', 'relu']], inplace=True)
```

---

## Day 5：模型压缩 — 剪枝与蒸馏

### 5.1 非结构化剪枝

```python
import torch.nn.utils.prune as prune

# L1 非结构化剪枝 30% 的权重
prune.l1_unstructured(module, name='weight', amount=0.3)

# 查看剪枝 mask
print(module.weight_orig)    # 原始权重
print(module.weight_mask)    # 剪枝 mask
print(module.weight)         # 应用 mask 后的权重

# 移除剪枝 re-parameterization，永久化 mask
prune.remove(module, 'weight')
```

### 5.2 结构化剪枝

```python
# 按通道剪枝
prune.ln_structured(module, name='weight', amount=0.3, n=2, dim=0)
```

### 5.3 知识蒸馏

```python
def distillation_loss(student_logits, teacher_logits, labels, T=4.0, alpha=0.7):
    # 软标签损失
    soft_loss = nn.KLDivLoss(reduction='batchmean')(
        nn.functional.log_softmax(student_logits / T, dim=1),
        nn.functional.softmax(teacher_logits / T, dim=1)
    ) * (T * T)

    # 硬标签损失
    hard_loss = nn.CrossEntropyLoss()(student_logits, labels)

    return alpha * soft_loss + (1 - alpha) * hard_loss
```

---

## Day 6：模型优化工具链

### 6.1 TorchScript 导出

```python
# tracing: 记录实际运算
scripted = torch.jit.trace(model, example_input)

# scripting: 分析 Python 代码
scripted = torch.jit.script(model)

# 保存
scripted.save('model.pt')

# 加载
loaded = torch.jit.load('model.pt')
```

### 6.2 ONNX 导出

```python
torch.onnx.export(
    model,
    example_input,
    'model.onnx',
    opset_version=14,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={
        'input': {0: 'batch_size'},
        'output': {0: 'batch_size'},
    }
)
```

### 6.3 TensorRT 对接概念

ONNX → TensorRT 的流程：
1. PyTorch 导出 ONNX
2. `trtexec --onnx=model.onnx --saveEngine=model.engine`
3. TensorRT 做层融合、精度校准、kernel 自动调优

---

## Day 7：工程化实践

### 7.1 配置文件管理

```yaml
# config.yaml
model:
  name: resnet18
  num_classes: 10
  pretrained: true

training:
  epochs: 100
  batch_size: 64
  lr: 0.001
  weight_decay: 0.0001
  scheduler: cosine
```

### 7.2 日志系统

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('train.log'),
        logging.StreamHandler(),
    ]
)
logger = logging.getLogger(__name__)
```

### 7.3 实验管理

- **wandb**：云端实验跟踪，可视化对比
- **mlflow**：本地/云端实验管理，模型注册

---

## 第3周关键词速查

`torch.cuda.amp`, `autocast`, `GradScaler`, `DataParallel`, `DistributedDataParallel`, `init_process_group`, `NCCL`, `all-reduce`, `no_sync`, `quantization`, `dynamic quant`, `QAT`, `fuse_modules`, `prune`, `lottery ticket hypothesis`, `knowledge distillation`, `TorchScript`, `torch.jit.trace`, `torch.jit.script`, `onnx.export`, `dynamic_axes`, `TensorRT`, `FP16/INT8`
