# Day 6：训练监控与可视化

---

## 一、TensorBoard 集成

### 1.1 TensorBoard 简介

TensorBoard 是 TensorFlow 生态的可视化工具，PyTorch 通过 `torch.utils.tensorboard` 提供原生支持。它可以实时监控训练过程中的各种指标，帮助调试和优化模型。

### 1.2 基本使用

```python
from torch.utils.tensorboard import SummaryWriter

# 创建 writer
writer = SummaryWriter('runs/experiment_1')
# 'runs/experiment_1' 是日志目录

# 记录标量
writer.add_scalar('Loss/train', loss, global_step)
writer.add_scalar('Loss/val', val_loss, global_step)
writer.add_scalar('Accuracy/train', acc, global_step)
writer.add_scalar('Learning_Rate', lr, global_step)

# 关闭 writer
writer.close()
```

### 1.3 启动 TensorBoard

```bash
# 在命令行启动
tensorboard --logdir=runs --port=6006

# 多实验对比
tensorboard --logdir_spec=exp1:runs/exp1,exp2:runs/exp2

# 浏览器打开
# http://localhost:6006
```

---

## 二、SummaryWriter API 详解

### 2.1 add_scalar — 标量记录

```python
writer.add_scalar(
    tag='Loss/train',     # 标签名 (支持 / 分组的层级结构)
    scalar_value=0.5,     # 标量值
    global_step=100,      # 全局步数 (x 轴)
    walltime=None,        # 可选: 时间戳
)

# 记录多条曲线
for lr in [0.01, 0.001, 0.0001]:
    writer.add_scalar('Learning_Rate', lr, global_step)
```

### 2.2 add_scalars — 多标量对比

```python
# 在同一张图上绘制多条曲线
writer.add_scalars('Loss', {
    'train': train_loss,
    'val': val_loss,
}, global_step)

writer.add_scalars('Accuracy', {
    'train': train_acc,
    'val': val_acc,
}, global_step)
```

### 2.3 add_histogram — 直方图

```python
# 记录权重/梯度分布
for name, param in model.named_parameters():
    writer.add_histogram(f'Weights/{name}', param, global_step)
    if param.grad is not None:
        writer.add_histogram(f'Gradients/{name}', param.grad, global_step)

# 自定义数据
writer.add_histogram('distribution', torch.randn(1000), global_step)
```

### 2.4 add_image — 图像记录

```python
# 单张图像 (CHW 格式, float32 [0,1] 或 uint8 [0,255])
writer.add_image('input', img_tensor, global_step)

# 多张图像 (网格)
writer.add_images('batch', batch_tensor, global_step, nrow=8)

# 使用 torchvision 的 make_grid
from torchvision.utils import make_grid
grid = make_grid(batch_tensor, nrow=8, normalize=True)
writer.add_image('batch_grid', grid, global_step)
```

### 2.5 add_graph — 模型结构

```python
# 记录计算图
writer.add_graph(
    model,                          # 模型
    input_to_model=input_sample,    # 输入样本
    verbose=True,                   # 是否打印层信息
)

# 注意: input_sample 不需要 requires_grad
input_sample = torch.randn(1, 3, 224, 224)
writer.add_graph(model, input_sample)
```

### 2.6 add_text — 文本记录

```python
# 记录超参数文本
writer.add_text('Config', f'lr={lr}, batch_size={bs}, epochs={epochs}', 0)

# 记录训练日志
writer.add_text('Log', f'Epoch {epoch}: val_acc={val_acc:.4f}', epoch)
```

### 2.7 add_embedding — 向量可视化

```python
# 高维向量降维可视化 (t-SNE / PCA)
writer.add_embedding(
    features,                       # (N, D) 特征矩阵
    metadata=labels,                # (N,) 标签
    label_img=images,               # (N, C, H, W) 对应图像
    global_step=0,
    tag='embeddings',
)
```

### 2.8 add_pr_curve — PR 曲线

```python
# 精确率-召回率曲线
writer.add_pr_curve(
    tag='PR_curve/class_0',
    labels=ground_truth,            # (N,) 0/1 标签
    predictions=predictions,        # (N,) 预测概率
    global_step=epoch,
)
```

### 2.9 add_hparams — 超参数记录

```python
# 记录超参数和对应指标
writer.add_hparams(
    hparam_dict={
        'lr': 0.01,
        'batch_size': 64,
        'optimizer': 'SGD',
    },
    metric_dict={
        'hparam/accuracy': best_acc,
        'hparam/loss': best_loss,
    },
)
```

---

## 三、训练监控最佳实践

### 3.1 监控项清单

| 监控项 | 方法 | 频率 | 作用 |
|--------|------|------|------|
| 训练 Loss | `add_scalar` | 每 batch | 确认损失在下降 |
| 验证 Loss | `add_scalar` | 每 epoch | 检测过拟合 |
| 训练/验证 Accuracy | `add_scalar` | 每 epoch | 跟踪模型性能 |
| 学习率 | `add_scalar` | 每 epoch | 确认调度器正常 |
| 权重直方图 | `add_histogram` | 每 N 步 | 检测权重异常 |
| 梯度直方图 | `add_histogram` | 每 N 步 | 检测梯度消失/爆炸 |
| 梯度范数 | `add_scalar` | 每 N 步 | 监控梯度健康度 |
| 输入图像 | `add_images` | 每 epoch | 确认数据正确 |
| 预测结果 | `add_images` | 每 epoch | 可视化模型输出 |
| 模型图 | `add_graph` | 训练开始时 | 理解模型结构 |

### 3.2 完整监控模板

```python
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

writer = SummaryWriter('runs/experiment_1')

def log_training(writer, model, epoch, train_loss, val_loss, train_acc, val_acc,
                 optimizer, train_loader, global_step, log_interval=100):
    # 1. 标量指标
    writer.add_scalars('Loss', {'train': train_loss, 'val': val_loss}, epoch)
    writer.add_scalars('Accuracy', {'train': train_acc, 'val': val_acc}, epoch)

    # 2. 学习率
    for i, param_group in enumerate(optimizer.param_groups):
        writer.add_scalar(f'LR/group_{i}', param_group['lr'], epoch)

    # 3. 权重和梯度
    for name, param in model.named_parameters():
        writer.add_histogram(f'Weights/{name}', param, epoch)
        if param.grad is not None:
            writer.add_histogram(f'Gradients/{name}', param.grad, epoch)
            writer.add_scalar(f'GradNorm/{name}', param.grad.norm(), epoch)

    # 4. 参数统计
    for name, param in model.named_parameters():
        writer.add_scalar(f'ParamMean/{name}', param.data.mean(), epoch)
        writer.add_scalar(f'ParamStd/{name}', param.data.std(), epoch)

def log_images(writer, model, val_loader, epoch, device, num_images=16):
    model.eval()
    with torch.no_grad():
        data, target = next(iter(val_loader))
        data = data[:num_images].to(device)
        output = model(data)

        # 输入图像
        grid = make_grid(data.cpu(), nrow=4, normalize=True)
        writer.add_image('Input', grid, epoch)

        # 预测 vs 真实
        preds = output.argmax(dim=1)
        writer.add_text('Predictions',
                        f'Pred: {preds.cpu().tolist()}\nTrue: {target[:num_images].tolist()}',
                        epoch)
    model.train()
```

---

## 四、梯度监控

### 4.1 梯度范数监控

```python
def log_gradient_norms(model, writer, global_step):
    """记录每层梯度的 L2 范数"""
    total_norm = 0.0
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.data.norm(2).item()
            total_norm += grad_norm ** 2
            writer.add_scalar(f'GradNorm/{name}', grad_norm, global_step)

    total_norm = total_norm ** 0.5
    writer.add_scalar('GradNorm/total', total_norm, global_step)
    return total_norm
```

### 4.2 梯度异常检测

```python
def check_gradient_health(model):
    """检测梯度异常"""
    issues = []

    for name, param in model.named_parameters():
        if param.grad is not None:
            grad = param.grad.data

            # 梯度为 NaN
            if torch.isnan(grad).any():
                issues.append(f'{name}: NaN gradient')

            # 梯度为 Inf
            if torch.isinf(grad).any():
                issues.append(f'{name}: Inf gradient')

            # 梯度消失 (范数极小)
            grad_norm = grad.norm().item()
            if grad_norm < 1e-7:
                issues.append(f'{name}: Vanishing gradient (norm={grad_norm:.2e})')

            # 梯度爆炸 (范数极大)
            if grad_norm > 1e3:
                issues.append(f'{name}: Exploding gradient (norm={grad_norm:.2e})')

    if issues:
        print("⚠️ Gradient Issues:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("✅ Gradients are healthy")

    return issues
```

### 4.3 梯度/权重比监控

```python
def log_grad_weight_ratio(model, writer, global_step):
    """监控梯度/权重比，判断参数更新幅度"""
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.data.norm(2).item()
            weight_norm = param.data.norm(2).item()
            ratio = grad_norm / (weight_norm + 1e-8)
            writer.add_scalar(f'GradWeightRatio/{name}', ratio, global_step)
            # 正常范围: 1e-3 ~ 1e-1
            # 过大: 学习率可能太高
            # 过小: 学习率可能太低或梯度消失
```

---

## 五、GPU 利用率监控

### 5.1 nvidia-smi 命令

```bash
# 实时监控 (每秒刷新)
nvidia-smi -l 1

# 查看详细信息
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu --format=csv -l 1

# 查看进程占用
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
```

### 5.2 Python 中监控 GPU

```python
import torch

def log_gpu_stats(writer, global_step):
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        reserved = torch.cuda.memory_reserved() / 1024**3
        max_allocated = torch.cuda.max_memory_allocated() / 1024**3

        writer.add_scalar('GPU/Memory_Allocated_GB', allocated, global_step)
        writer.add_scalar('GPU/Memory_Reserved_GB', reserved, global_step)
        writer.add_scalar('GPU/Memory_Max_Allocated_GB', max_allocated, global_step)

def print_gpu_stats():
    if torch.cuda.is_available():
        print(f"Allocated: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
        print(f"Reserved:  {torch.cuda.memory_reserved()/1024**3:.2f} GB")
        print(f"Max:       {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")
```

### 5.3 GPU 利用率低的原因与优化

| 原因 | 症状 | 优化方法 |
|------|------|----------|
| 数据加载慢 | GPU 利用率波动 | 增加 num_workers, pin_memory |
| batch_size 太小 | GPU 利用率低 | 增大 batch_size 或梯度累加 |
| CPU 预处理慢 | GPU 等待 | 使用 DALI, 减少在线预处理 |
| 频繁 CPU↔GPU 传输 | 利用率低 | 减少 .item(), .cpu() 调用 |
| 模型太小 | 利用率低 | 增大模型或增加数据并行 |

---

## 六、训练曲线分析

### 6.1 正常训练曲线

```
Loss
 |\
 | \
 |  \___________
 |   \
 |    \__________
 |________________
   Train Loss      Val Loss

特征:
- 训练 Loss 持续下降
- 验证 Loss 先降后趋于平稳
- 两者差距不大
```

### 6.2 过拟合

```
Loss
 |\
 | \
 |  \____  ___
 |   \   \/  ↑
 |    \_/
 |________________
   Train Loss      Val Loss (先降后升)

特征:
- 训练 Loss 持续下降
- 验证 Loss 先降后升
- 差距越来越大

解决:
- 增加数据/数据增强
- 正则化 (Dropout, Weight Decay)
- 早停 (Early Stopping)
- 减小模型容量
```

### 6.3 欠拟合

```
Loss
 |\
 | \
 |  \___________
 |   \___________  ← 两条线都很高
 |    \___________
 |________________
   Train Loss      Val Loss

特征:
- 训练 Loss 和验证 Loss 都很高
- 差距不大

解决:
- 增大模型容量
- 减小正则化
- 增加训练时间
- 检查数据和标签是否正确
```

### 6.4 学习率问题

```
学习率太大:
Loss
 |  /\ /\
 | /  X  \
 |/  / \  \
 |________________
 训练不稳定, Loss 震荡

学习率太小:
Loss
 |\
 | \
 |  \
 |   \___________  ← 下降极慢
 |    \___________
 |________________
```

---

## 七、Early Stopping

### 7.1 实现方式

```python
class EarlyStopping:
    def __init__(self, patience=7, min_delta=0.0, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop

# 使用
early_stopping = EarlyStopping(patience=10, mode='min')
for epoch in range(num_epochs):
    train_loss = train(...)
    val_loss = evaluate(...)
    if early_stopping(val_loss):
        print(f"Early stopping at epoch {epoch}")
        break
```

---

## 八、其他可视化工具

### 8.1 Weights & Biases (wandb)

```python
import wandb

# 初始化
wandb.init(project='my_project', config={
    'lr': 0.01,
    'batch_size': 64,
    'epochs': 100,
})

# 记录
wandb.log({'loss': loss, 'accuracy': acc}, step=global_step)

# 记录模型
wandb.watch(model, log='all', log_freq=100)

# 结束
wandb.finish()
```

### 8.2 MLflow

```python
import mlflow

mlflow.start_run()
mlflow.log_param('lr', 0.01)
mlflow.log_metric('loss', loss, step=global_step)
mlflow.pytorch.log_model(model, 'model')
mlflow.end_run()
```

---

## 九、源码阅读指引

### torch/utils/tensorboard/

| 文件 | 关注点 |
|------|--------|
| `writer.py` | `SummaryWriter` 的实现，各 `add_*` 方法 |
| `summary.py` | 事件序列化和写入 |

---

## 本日关键词

`SummaryWriter`, `add_scalar`, `add_scalars`, `add_histogram`, `add_image`, `add_graph`, `add_text`, `add_embedding`, `add_hparams`, `add_pr_curve`, `make_grid`, `梯度监控`, `梯度范数`, `梯度消失`, `梯度爆炸`, `GPU监控`, `nvidia-smi`, `EarlyStopping`, `wandb`, `MLflow`, `过拟合`, `欠拟合`, `学习率调度`
