# Day 7：工程化实践

---

## 一、配置文件管理

### 1.1 YAML 配置

```yaml
# config.yaml
model:
  name: resnet18
  num_classes: 10
  pretrained: true

data:
  root: ./data
  batch_size: 64
  num_workers: 4
  pin_memory: true

training:
  epochs: 100
  lr: 0.001
  weight_decay: 0.0001
  optimizer: adamw
  scheduler: cosine
  warmup_epochs: 5

logging:
  log_dir: ./runs
  log_interval: 50
  save_interval: 10

checkpoint:
  dir: ./checkpoints
  save_best: true
  metric: val_acc
  mode: max
```

### 1.2 配置加载

```python
import yaml
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class Config:
    # 模型
    model_name: str = 'resnet18'
    num_classes: int = 10
    pretrained: bool = True

    # 数据
    batch_size: int = 64
    num_workers: int = 4

    # 训练
    epochs: int = 100
    lr: float = 0.001
    weight_decay: float = 1e-4

    # 路径
    checkpoint_dir: str = './checkpoints'
    log_dir: str = './runs'

    @classmethod
    def from_yaml(cls, path):
        with open(path, 'r') as f:
            cfg = yaml.safe_load(f)
        return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})

config = Config.from_yaml('config.yaml')
```

---

## 二、日志系统

### 2.1 Python logging

```python
import logging
import sys

def setup_logger(name, log_file=None, level=logging.INFO):
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 控制台输出
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    # 文件输出
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger

logger = setup_logger('train', 'train.log')
logger.info('Training started')
logger.warning('Learning rate is high')
logger.error('NaN loss detected')
```

### 2.2 结构化日志

```python
import json
import time

class TrainingLogger:
    def __init__(self, log_dir):
        self.log_dir = log_dir
        self.metrics = []

    def log(self, epoch, train_loss, val_loss, train_acc, val_acc, lr, **kwargs):
        entry = {
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'train_acc': train_acc,
            'val_acc': val_acc,
            'lr': lr,
            'timestamp': time.time(),
            **kwargs,
        }
        self.metrics.append(entry)

        with open(f'{self.log_dir}/metrics.jsonl', 'a') as f:
            f.write(json.dumps(entry) + '\n')
```

---

## 三、实验管理

### 3.1 Weights & Biases (wandb)

```python
import wandb

# 初始化
wandb.init(
    project='my-project',
    name='experiment-1',
    config={
        'lr': 0.001,
        'batch_size': 64,
        'epochs': 100,
    },
)

# 记录指标
wandb.log({
    'loss': loss,
    'accuracy': acc,
    'learning_rate': lr,
}, step=global_step)

# 记录模型
wandb.watch(model, log='all', log_freq=100)

# 记录图像
wandb.log({
    'predictions': wandb.Image(grid_image),
})

# 结束
wandb.finish()
```

### 3.2 MLflow

```python
import mlflow

mlflow.set_experiment('my-experiment')

with mlflow.start_run():
    # 记录参数
    mlflow.log_param('lr', 0.001)
    mlflow.log_param('batch_size', 64)

    # 记录指标
    mlflow.log_metric('loss', loss, step=epoch)
    mlflow.log_metric('accuracy', acc, step=epoch)

    # 记录模型
    mlflow.pytorch.log_model(model, 'model')

    # 记录文件
    mlflow.log_artifact('config.yaml')
```

---

## 四、代码组织

### 4.1 推荐项目结构

```
project/
├── configs/              # 配置文件
│   ├── default.yaml
│   └── experiment_1.yaml
├── src/
│   ├── __init__.py
│   ├── data/            # 数据相关
│   │   ├── dataset.py
│   │   ├── transforms.py
│   │   └── dataloader.py
│   ├── models/          # 模型定义
│   │   ├── __init__.py
│   │   ├── backbone.py
│   │   └── head.py
│   ├── engine/          # 训练/评估引擎
│   │   ├── trainer.py
│   │   └── evaluator.py
│   └── utils/           # 工具函数
│       ├── logger.py
│       ├── metrics.py
│       └── checkpoint.py
├── scripts/             # 启动脚本
│   ├── train.sh
│   └── eval.sh
├── train.py             # 训练入口
├── eval.py              # 评估入口
├── requirements.txt
└── README.md
```

### 4.2 Trainer 类封装

```python
class Trainer:
    def __init__(self, model, criterion, optimizer, scheduler, device, config):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.best_metric = 0.0
        self.writer = SummaryWriter(config.log_dir)

    def train_one_epoch(self, train_loader, epoch):
        self.model.train()
        total_loss = 0.0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()

            if batch_idx % self.config.log_interval == 0:
                global_step = epoch * len(train_loader) + batch_idx
                self.writer.add_scalar('Loss/train_step', loss.item(), global_step)

        return total_loss / len(train_loader)

    @torch.no_grad()
    def evaluate(self, val_loader, epoch):
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        for data, target in val_loader:
            data, target = data.to(self.device), target.to(self.device)
            output = self.model(data)
            loss = self.criterion(output, target)
            total_loss += loss.item()
            correct += output.argmax(1).eq(target).sum().item()
            total += target.size(0)

        avg_loss = total_loss / len(val_loader)
        accuracy = correct / total
        return avg_loss, accuracy

    def fit(self, train_loader, val_loader):
        for epoch in range(self.config.epochs):
            train_loss = self.train_one_epoch(train_loader, epoch)
            val_loss, val_acc = self.evaluate(val_loader, epoch)
            self.scheduler.step()

            self.writer.add_scalars('Loss', {'train': train_loss, 'val': val_loss}, epoch)
            self.writer.add_scalar('Accuracy/val', val_acc, epoch)

            if val_acc > self.best_metric:
                self.best_metric = val_acc
                self.save_checkpoint(epoch, val_acc, 'best.pth')

            print(f'Epoch {epoch}: train_loss={train_loss:.4f}, val_acc={val_acc:.4f}')

    def save_checkpoint(self, epoch, metric, filename):
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metric': metric,
        }, f'{self.config.checkpoint_dir}/{filename}')
```

---

## 五、可复现性

### 5.1 随机种子设置

```python
import random
import numpy as np
import torch

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)
```

### 5.2 确定性操作

```python
# CUDA 确定性
torch.use_deterministic_algorithms(True)

# 注意: 某些操作没有确定性实现，会报错
# 可以用环境变量允许非确定性:
# CUBLAS_WORKSPACE_CONFIG=:4096:8
```

---

## 六、源码阅读指引

### 推荐阅读的开源项目

| 项目 | 学习点 |
|------|--------|
| `pytorch/examples` | 基础训练模板 |
| `huggingface/transformers` | 大规模工程化 |
| `facebookresearch/detectron2` | 检测框架设计 |
| `open-mmlab/mmdetection` | 模块化设计 |

---

## 本日关键词

`YAML配置`, `dataclass`, `logging`, `wandb`, `MLflow`, `实验管理`, `项目结构`, `Trainer封装`, `可复现性`, `随机种子`, `deterministic`, `checkpoint管理`, `结构化日志`, `配置驱动`
