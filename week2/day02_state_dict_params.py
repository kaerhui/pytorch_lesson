import torch
import torch.nn as nn
import torch.optim as optim


def demo_state_dict_structure():
    print("=" * 60)
    print("1. state_dict 结构详解")
    print("=" * 60)

    model = nn.Sequential(
        nn.Linear(10, 5),
        nn.ReLU(),
        nn.Linear(5, 2),
    )

    sd = model.state_dict()
    print("state_dict keys:")
    for key, value in sd.items():
        print(f"  {key}: shape={value.shape}, dtype={value.dtype}")

    print("\n--- 嵌套模块的 state_dict ---")
    class NestedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 64, 3),
                nn.BatchNorm2d(64),
            )
            self.head = nn.Linear(64, 10)

        def forward(self, x):
            return x

    nested = NestedModel()
    for key in nested.state_dict():
        print(f"  {key}")
    print()


def demo_load_state_dict():
    print("=" * 60)
    print("2. load_state_dict 详解")
    print("=" * 60)

    model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))
    sd = model.state_dict()

    print("--- strict=True (默认) ---")
    model.load_state_dict(sd)
    print("完全匹配: 加载成功")

    print("\n--- strict=False (允许不匹配) ---")
    partial_sd = {'0.weight': sd['0.weight'], '0.bias': sd['0.bias']}
    result = model.load_state_dict(partial_sd, strict=False)
    print(f"缺失的 keys: {result.missing_keys}")
    print(f"意外的 keys: {result.unexpected_keys}")

    print("\n--- 迁移学习: 加载预训练权重 ---")
    pretrained = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 3))
    new_model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 10))
    result = new_model.load_state_dict(pretrained.state_dict(), strict=False)
    print(f"缺失 (新分类层): {result.missing_keys}")
    print(f"意外 (旧分类层): {result.unexpected_keys}")
    print()


def demo_freeze_parameters():
    print("=" * 60)
    print("3. 参数冻结与迁移学习")
    print("=" * 60)

    class TransferModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.classifier = nn.Linear(64, 10)

        def forward(self, x):
            x = self.features(x)
            x = x.view(x.size(0), -1)
            return self.classifier(x)

    model = TransferModel()

    print("--- 冻结特征提取层 ---")
    for param in model.features.parameters():
        param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"可训练参数: {trainable:,}")
    print(f"冻结参数: {frozen:,}")

    print("\n--- 只训练分类层 ---")
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    print(f"优化器参数组数量: {len(optimizer.param_groups)}")

    print("\n--- BN 特殊处理: 冻结后用 eval 模式 ---")
    model.features.eval()
    model.classifier.train()
    print(f"features BN training: {model.features[1].training}")
    print(f"classifier training: {model.classifier.training}")
    print()


def demo_parameter_manipulation():
    print("=" * 60)
    print("4. 参数操作技巧")
    print("=" * 60)

    model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))

    print("--- 参数分组学习率 ---")
    optimizer = optim.Adam([
        {'params': model[0].parameters(), 'lr': 1e-4},
        {'params': model[2].parameters(), 'lr': 1e-3},
    ], lr=1e-3)
    for i, group in enumerate(optimizer.param_groups):
        print(f"参数组 {i}: lr={group['lr']}, 参数数量={len(group['params'])}")

    print("\n--- 梯度裁剪 ---")
    x = torch.randn(4, 10)
    y = torch.randint(0, 2, (4,))
    criterion = nn.CrossEntropyLoss()

    output = model(x)
    loss = criterion(output, y)
    loss.backward()

    total_norm_before = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    print(f"裁剪前总梯度范数: {total_norm_before:.4f}")

    total_norm_after = sum(p.grad.norm().item() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5
    print(f"裁剪后总梯度范数: {total_norm_after:.4f}")
    print()


def demo_getattr_interception():
    print("=" * 60)
    print("5. __getattr__ 拦截机制")
    print("=" * 60)

    class AttrDemo(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 5)
            self.register_buffer('counter', torch.tensor(0))

        def forward(self, x):
            return self.fc(x)

    m = AttrDemo()
    print(f"m.fc → 从 _modules 获取: {m.fc}")
    print(f"m.counter → 从 _buffers 获取: {m.counter}")
    print(f"m.training → Module 内置属性: {m.training}")

    try:
        _ = m.nonexistent
    except AttributeError as e:
        print(f"m.nonexistent → AttributeError: {e}")
    print()


if __name__ == "__main__":
    demo_state_dict_structure()
    demo_load_state_dict()
    demo_freeze_parameters()
    demo_parameter_manipulation()
    demo_getattr_interception()
