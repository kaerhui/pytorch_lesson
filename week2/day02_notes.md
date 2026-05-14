# Day 2：参数管理与状态字典

---

## 一、state_dict 详解

### 1.1 state_dict 的本质

`state_dict()` 递归遍历所有模块的 `_parameters` 和 `_buffers`（persistent=True），以模块路径为 key 返回一个 OrderedDict：

```python
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(10, 5),    # key 前缀: "0."
    nn.ReLU(),
    nn.Linear(5, 2),     # key 前缀: "2."
)

sd = model.state_dict()
for key, value in sd.items():
    print(f'{key}: {value.shape}')
# 0.weight: torch.Size([5, 10])
# 0.bias: torch.Size([5])
# 2.weight: torch.Size([2, 5])
# 2.bias: torch.Size([2])
```

### 1.2 嵌套模块的 key 命名规则

```python
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, 3)
        self.bn = nn.BatchNorm2d(64)

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(64, 10)

class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

model = AutoEncoder()
for key in model.state_dict().keys():
    print(key)
# encoder.conv.weight
# encoder.conv.bias
# encoder.bn.weight
# encoder.bn.bias
# encoder.bn.running_mean
# encoder.bn.running_var
# encoder.bn.num_batches_tracked
# decoder.fc.weight
# decoder.fc.bias
```

### 1.3 state_dict 的源码逻辑

```python
# 简化版 state_dict 实现
def state_dict(self, destination=None, prefix='', keep_vars=False):
    # 1. 遍历 _parameters
    for name, param in self._parameters.items():
        if param is not None:
            destination[prefix + name] = param if keep_vars else param.detach()

    # 2. 遍历 _buffers (persistent=True)
    for name, buf in self._buffers.items():
        if buf is not None and self._non_persistent_buffers_set is not None:
            if name not in self._non_persistent_buffers_set:
                destination[prefix + name] = buf if keep_vars else buf.detach()

    # 3. 递归遍历 _modules
    for name, module in self._modules.items():
        if module is not None:
            module.state_dict(destination, prefix + name + '.', keep_vars)

    return destination
```

---

## 二、load_state_dict 详解

### 2.1 strict 模式

```python
# strict=True (默认): key 必须完全匹配
model.load_state_dict(saved_dict, strict=True)
# 如果有多余或缺失的 key → RuntimeError

# strict=False: 允许 key 不完全匹配
result = model.load_state_dict(saved_dict, strict=False)
print(result.missing_keys)   # 模型有但 checkpoint 没有的 key
print(result.unexpected_keys) # checkpoint 有但模型没有的 key
```

### 2.2 迁移学习中的参数加载

```python
# 场景: 用 ImageNet 预训练权重初始化，但最后一层不同
pretrained_dict = torch.load('resnet50_imagenet.pth')
model = models.resnet50(num_classes=10)  # 最后一层是 10 类

# 方法1: strict=False
model.load_state_dict(pretrained_dict, strict=False)
# missing_keys: ['fc.weight', 'fc.bias']  ← 新的随机初始化
# unexpected_keys: [] (预训练的 fc 被忽略)

# 方法2: 手动过滤
model_dict = model.state_dict()
pretrained_dict = {k: v for k, v in pretrained_dict.items()
                   if k in model_dict and v.shape == model_dict[k].shape}
model_dict.update(pretrained_dict)
model.load_state_dict(model_dict)

# 方法3: 加载后替换
model.load_state_dict(pretrained_dict, strict=False)
model.fc = nn.Linear(model.fc.in_features, 10)  # 替换最后一层
```

### 2.3 版本兼容性处理

```python
# BN 的 num_batches_tracked 在不同版本间可能有差异
# load_state_dict 内部会调用 _load_from_state_dict 做版本兼容

# 自定义模块可以重写 _load_from_state_dict:
class MyModule(nn.Module):
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                               missing_keys, unexpected_keys, error_msgs):
        # 自定义加载逻辑
        # 例如: 处理旧版本没有的参数
        if prefix + 'new_param' not in state_dict:
            # 旧版本没有 new_param，使用默认值
            state_dict[prefix + 'new_param'] = self.new_param.data

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs
        )
```

---

## 三、参数冻结与微调

### 3.1 冻结参数

```python
# 方法1: 冻结特定层
for param in model.features.parameters():
    param.requires_grad = False

# 方法2: 冻结特定模块
for name, param in model.named_parameters():
    if 'classifier' not in name:  # 只训练 classifier
        param.requires_grad = False

# 方法3: 使用 apply
def freeze_module(m):
    for param in m.parameters():
        param.requires_grad = False

model.encoder.apply(freeze_module)
```

### 3.2 只训练部分参数

```python
# 只训练 classifier 层
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3,
)

# 或者更精确地指定
optimizer = torch.optim.Adam(
    model.classifier.parameters(),
    lr=1e-3,
)

# 查看可训练参数
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f'Trainable: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)')
```

### 3.3 渐进式解冻 (Gradual Unfreezing)

```python
# 阶段1: 只训练 classifier
for param in model.parameters():
    param.requires_grad = False
for param in model.classifier.parameters():
    param.requires_grad = True
train(epochs=5)

# 阶段2: 解冻 layer4
for param in model.layer4.parameters():
    param.requires_grad = True
train(epochs=5)

# 阶段3: 全部解冻
for param in model.parameters():
    param.requires_grad = True
train(epochs=10)
```

---

## 四、参数分组与差异化学习率

### 4.1 参数组

```python
# 不同层使用不同学习率
optimizer = torch.optim.SGD([
    {'params': model.features.parameters(), 'lr': 1e-4},   # 特征层: 小学习率
    {'params': model.classifier.parameters(), 'lr': 1e-3}, # 分类层: 大学习率
], momentum=0.9, weight_decay=1e-4)

# 查看参数组
for i, group in enumerate(optimizer.param_groups):
    print(f'Group {i}: lr={group["lr"]}, params={len(group["params"])}')
```

### 4.2 权重衰减排除

```python
# BN 的 bias 和 bias 通常不做 weight decay
param_groups = [
    {
        'params': [p for n, p in model.named_parameters()
                   if 'bias' not in n and 'bn' not in n],
        'weight_decay': 1e-4,
    },
    {
        'params': [p for n, p in model.named_parameters()
                   if 'bias' in n or 'bn' in n],
        'weight_decay': 0.0,
    },
]
optimizer = torch.optim.SGD(param_groups, lr=0.1, momentum=0.9)
```

---

## 五、模型保存与加载最佳实践

### 5.1 保存方式对比

```python
# 方式1: 保存 state_dict (推荐)
torch.save(model.state_dict(), 'model.pth')
model.load_state_dict(torch.load('model.pth'))

# 方式2: 保存完整 checkpoint
torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scheduler_state_dict': scheduler.state_dict(),
    'best_acc': best_acc,
    'scaler_state_dict': scaler.state_dict(),  # AMP
}, 'checkpoint.pth')

# 方式3: 保存完整模型 (不推荐)
torch.save(model, 'model_full.pth')
model = torch.load('model_full.pth')
# 问题: 依赖代码结构，pickle 不安全，跨平台可能出错
```

### 5.2 安全加载

```python
# 指定设备加载
state_dict = torch.load('model.pth', map_location='cpu')
model.load_state_dict(state_dict)

# weights_only=True (PyTorch 2.0+，更安全)
state_dict = torch.load('model.pth', map_location='cpu', weights_only=True)
```

---

## 六、源码阅读指引

### torch/nn/modules/module.py

| 方法 | 关注点 |
|------|--------|
| `state_dict` | 递归遍历 `_parameters` 和 `_buffers` |
| `_save_to_state_dict` | 单模块级别的保存逻辑 |
| `load_state_dict` | strict 参数处理，missing/unexpected keys |
| `_load_from_state_dict` | 单模块级别的加载逻辑，版本兼容 |
| `parameters` | 递归收集所有 `_parameters` |
| `named_parameters` | 递归收集带路径名的参数 |
| `buffers` | 递归收集所有 `_buffers` |

---

## 本日关键词

`state_dict`, `load_state_dict`, `strict`, `missing_keys`, `unexpected_keys`, `_load_from_state_dict`, `requires_grad`, `参数冻结`, `渐进式解冻`, `参数分组`, `差异化学习率`, `weight_decay`, `checkpoint`, `map_location`, `weights_only`, `迁移学习`
