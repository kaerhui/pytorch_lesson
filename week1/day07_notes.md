# Day 7：阶段性项目 — 分类任务闭环

---

## 一、项目概述

### 1.1 目标

完成一个端到端的图像分类项目，涵盖：
- 数据集构建与预处理
- 模型定义（基于预训练 ResNet）
- 完整训练循环
- Checkpoint 保存与加载
- 测试评估
- 推理部署

### 1.2 技术栈

```
数据: CIFAR-10 (torchvision 自动下载)
模型: ResNet18 (torchvision 预训练)
训练: SGD + CosineAnnealingLR
监控: TensorBoard
设备: CUDA (如有)
```

---

## 二、数据集构建

### 2.1 CIFAR-10 数据集

```python
from torchvision import datasets, transforms

# CIFAR-10 信息:
# 训练集: 50,000 张 32x32 彩色图像
# 测试集: 10,000 张
# 类别: 10 类 (飞机、汽车、鸟、猫、鹿、狗、青蛙、马、船、卡车)
# 每类: 6,000 张

# 类别映射
classes = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')
```

### 2.2 数据增强配置

```python
# 训练集增强 (CIFAR-10 标准配置)
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),           # 随机裁剪 + padding
    transforms.RandomHorizontalFlip(),               # 随机水平翻转
    transforms.ToTensor(),                           # PIL → Tensor
    transforms.Normalize(                            # 标准化
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2470, 0.2435, 0.2616],
    ),
])

# 测试集增强 (不做随机增强)
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2470, 0.2435, 0.2616],
    ),
])
```

### 2.3 DataLoader 构建

```python
train_dataset = datasets.CIFAR10(
    root='./data', train=True, download=True, transform=train_transform
)
test_dataset = datasets.CIFAR10(
    root='./data', train=False, download=True, transform=test_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
    drop_last=True,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
)
```

---

## 三、模型定义

### 3.1 使用预训练 ResNet18

```python
import torchvision.models as models
import torch.nn as nn

# 加载预训练模型
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# 修改最后一层 (ImageNet 1000类 → CIFAR-10 10类)
num_features = model.fc.in_features  # 512
model.fc = nn.Linear(num_features, 10)

# 修改第一层卷积 (ImageNet 224x224 → CIFAR-10 32x32)
# 原始: 7x7, stride=2, padding=3
# 修改: 3x3, stride=1, padding=1
model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)

# 删除 MaxPool (32x32 太小，不需要下采样)
model.maxpool = nn.Identity()
```

### 3.2 自定义模型

```python
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
```

### 3.3 模型参数统计

```python
def count_parameters(model):
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total params:     {total:>10,}')
    print(f'Trainable params: {trainable:>10,}')
    print(f'Frozen params:    {total - trainable:>10,}')
    return total, trainable

# ResNet18: ~11.2M 参数
# SimpleCNN: ~3.5M 参数
```

---

## 四、完整训练循环

### 4.1 训练配置

```python
import torch
import torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = SGD(
    model.parameters(),
    lr=0.1,
    momentum=0.9,
    weight_decay=5e-4,
)
scheduler = CosineAnnealingLR(optimizer, T_max=200, eta_min=1e-6)
```

### 4.2 训练一个 Epoch

```python
def train_one_epoch(model, loader, criterion, optimizer, device, epoch, writer=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(loader):
        data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()

        # 统计
        running_loss += loss.item() * data.size(0)
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

        # TensorBoard 记录 (每 100 步)
        global_step = epoch * len(loader) + batch_idx
        if writer and batch_idx % 100 == 0:
            writer.add_scalar('Loss/train_step', loss.item(), global_step)

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy
```

### 4.3 验证

```python
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
            output = model(data)
            loss = criterion(output, target)

            running_loss += loss.item() * data.size(0)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy
```

### 4.4 主训练循环

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('runs/cifar10_resnet18')
best_val_acc = 0.0

for epoch in range(num_epochs):
    # 训练
    train_loss, train_acc = train_one_epoch(
        model, train_loader, criterion, optimizer, device, epoch, writer
    )

    # 验证
    val_loss, val_acc = evaluate(model, test_loader, criterion, device)

    # 学习率调度
    scheduler.step()

    # TensorBoard 记录
    writer.add_scalars('Loss', {'train': train_loss, 'val': val_loss}, epoch)
    writer.add_scalars('Accuracy', {'train': train_acc, 'val': val_acc}, epoch)
    writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)

    # 打印日志
    print(f'Epoch [{epoch+1}/{num_epochs}] '
          f'Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | '
          f'Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% | '
          f'LR: {optimizer.param_groups[0]["lr"]:.6f}')

    # 保存最佳模型
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        save_checkpoint(model, optimizer, epoch, val_acc, 'best_model.pth')

    # 定期保存
    if (epoch + 1) % 50 == 0:
        save_checkpoint(model, optimizer, epoch, val_acc, f'checkpoint_epoch{epoch+1}.pth')

writer.close()
print(f'Best Validation Accuracy: {best_val_acc:.2f}%')
```

---

## 五、Checkpoint 保存与加载

### 5.1 保存 Checkpoint

```python
def save_checkpoint(model, optimizer, epoch, val_acc, filepath):
    """保存完整的训练检查点"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_acc': val_acc,
    }
    torch.save(checkpoint, filepath)
    print(f'Checkpoint saved: {filepath} (val_acc={val_acc:.2f}%)')

# 仅保存模型权重 (推理用)
torch.save(model.state_dict(), 'model_weights.pth')

# 保存完整模型 (不推荐, 依赖代码结构)
torch.save(model, 'full_model.pth')
```

### 5.2 加载 Checkpoint

```python
def load_checkpoint(model, optimizer, filepath, device='cpu'):
    """加载训练检查点，恢复训练状态"""
    checkpoint = torch.load(filepath, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    val_acc = checkpoint['val_acc']

    # 如果模型在 GPU 上，需要将 optimizer 的状态也移到 GPU
    if device != 'cpu':
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)

    print(f'Checkpoint loaded: {filepath} (epoch={epoch}, val_acc={val_acc:.2f}%)')
    return epoch, val_acc

# 仅加载模型权重 (推理用)
model.load_state_dict(torch.load('model_weights.pth', map_location=device))
model.eval()
```

### 5.3 跨设备加载

```python
# GPU → CPU
checkpoint = torch.load('checkpoint.pth', map_location='cpu')
model.load_state_dict(checkpoint['model_state_dict'])

# CPU → GPU
checkpoint = torch.load('checkpoint.pth', map_location='cuda:0')
model.load_state_dict(checkpoint['model_state_dict'])

# 多 GPU → 单 GPU
checkpoint = torch.load('checkpoint.pth')
# 去除 'module.' 前缀
new_state_dict = {}
for k, v in checkpoint['model_state_dict'].items():
    name = k.replace('module.', '') if k.startswith('module.') else k
    new_state_dict[name] = v
model.load_state_dict(new_state_dict)
```

---

## 六、测试评估

### 6.1 完整评估流程

```python
def test_model(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0
    class_correct = [0] * 10
    class_total = [0] * 10

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = output.max(1)

            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            # 每类统计
            for i in range(target.size(0)):
                label = target[i].item()
                class_total[label] += 1
                if predicted[i] == target[i]:
                    class_correct[label] += 1

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(target.cpu().numpy())

    # 总体准确率
    print(f'Overall Accuracy: {100.0 * correct / total:.2f}%')

    # 每类准确率
    for i in range(10):
        acc = 100.0 * class_correct[i] / class_total[i]
        print(f'  {classes[i]:>8s}: {acc:.2f}% ({class_correct[i]}/{class_total[i]})')

    return all_preds, all_labels
```

### 6.2 混淆矩阵可视化

```python
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def plot_confusion_matrix(labels, preds, classes):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    plt.show()
```

---

## 七、推理部署

### 7.1 单张图像推理

```python
from PIL import Image
from torchvision import transforms

def predict_single_image(model, image_path, device, classes):
    model.eval()

    # 预处理 (与测试集一致)
    transform = transforms.Compose([
        transforms.Resize(32),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2470, 0.2435, 0.2616],
        ),
    ])

    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)  # 添加 batch 维度

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted = probabilities.max(1)

    class_name = classes[predicted.item()]
    confidence = confidence.item()

    print(f'Prediction: {class_name} (confidence: {confidence:.4f})')
    return class_name, confidence
```

### 7.2 批量推理

```python
def batch_predict(model, dataloader, device):
    model.eval()
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():
        for data, _ in dataloader:
            data = data.to(device, non_blocking=True)
            output = model(data)
            probs = torch.softmax(output, dim=1)
            _, predicted = probs.max(1)

            all_predictions.extend(predicted.cpu().numpy())
            all_probabilities.extend(probs.cpu().numpy())

    return all_predictions, all_probabilities
```

---

## 八、项目工程化

### 8.1 配置管理

```python
from dataclasses import dataclass

@dataclass
class Config:
    # 数据
    data_root: str = './data'
    batch_size: int = 128
    num_workers: int = 4

    # 模型
    model_name: str = 'resnet18'
    num_classes: int = 10
    pretrained: bool = True

    # 训练
    epochs: int = 200
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    grad_clip: float = 5.0

    # 调度器
    scheduler: str = 'cosine'
    T_max: int = 200
    eta_min: float = 1e-6

    # 保存
    checkpoint_dir: str = './checkpoints'
    log_dir: str = './runs'
```

### 8.2 完整项目结构

```
project/
├── config.py          # 配置
├── dataset.py         # 数据集和数据加载
├── model.py           # 模型定义
├── train.py           # 训练循环
├── evaluate.py        # 评估
├── utils.py           # 工具函数
├── checkpoints/       # 模型检查点
├── runs/              # TensorBoard 日志
└── data/              # 数据集
```

---

## 九、常见问题排查

### 9.1 训练不收敛

| 症状 | 可能原因 | 排查方法 |
|------|----------|----------|
| Loss 不下降 | 学习率过大/过小 | 尝试 lr=0.01 |
| Loss 震荡 | 学习率过大 | 降低学习率 |
| Loss = NaN | 梯度爆炸 | 梯度裁剪, 降低学习率 |
| 准确率不变 | 标签错误 | 检查数据加载 |
| 训练慢 | 数据加载瓶颈 | 监控 GPU 利用率 |

### 9.2 调试技巧

```python
# 1. 过拟合单个 batch (验证代码正确性)
single_batch = next(iter(train_loader))
for epoch in range(100):
    data, target = single_batch
    output = model(data)
    loss = criterion(output, target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print(f'Epoch {epoch}: Loss={loss.item():.4f}')
# 如果 Loss 不降到接近 0，说明代码有 bug

# 2. 检查数据
data, target = next(iter(train_loader))
print(f'Data shape: {data.shape}, dtype: {data.dtype}')
print(f'Target shape: {target.shape}, dtype: {target.dtype}')
print(f'Data range: [{data.min():.3f}, {data.max():.3f}]')
print(f'Target unique: {target.unique()}')

# 3. 检查梯度
for name, param in model.named_parameters():
    if param.grad is not None:
        print(f'{name}: grad_norm={param.grad.norm():.6f}')
```

---

## 十、源码阅读指引

### torchvision/models/resnet.py

| 类/方法 | 关注点 |
|---------|--------|
| `BasicBlock` | 残差连接 `out += identity` |
| `Bottleneck` | 1x1→3x3→1x1 结构 |
| `ResNet` | `_make_layer` 构建各 stage |
| `resnet18` | 模型构建函数 |

### torchvision/datasets/cifar.py

| 类/方法 | 关注点 |
|---------|--------|
| `CIFAR10` | 数据下载、解析、`__getitem__` |

---

## 本日关键词

`CIFAR-10`, `ResNet18`, `预训练模型`, `迁移学习`, `freeze`, `SGD`, `momentum`, `weight_decay`, `CosineAnnealingLR`, `Checkpoint`, `state_dict`, `load_state_dict`, `map_location`, `confusion_matrix`, `EarlyStopping`, `过拟合单batch`, `Config`, `推理部署`
