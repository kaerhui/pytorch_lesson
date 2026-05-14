import torch
import torch.nn as nn
import torch.nn.quantized as nnq


class SimpleConvModel(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = x.view(x.size(0), -1)
        return self.fc(x)


def demo_quantization_concepts():
    print("=" * 60)
    print("1. 量化基本概念")
    print("=" * 60)

    print("--- 对称量化 vs 非对称量化 ---")
    print()
    print("对称量化: Q(x) = round(x / scale)")
    print("  scale = max(|x|) / (2^(bit-1) - 1)")
    print("  zero_point = 0")
    print("  适用于权重 (通常以 0 为中心)")
    print()
    print("非对称量化: Q(x) = round(x / scale) + zero_point")
    print("  scale = (max - min) / (2^bit - 1)")
    print("  zero_point = round(-min / scale)")
    print("  适用于激活值 (可能偏移 0)")
    print()

    print("--- per-tensor vs per-channel ---")
    fp32_tensor = torch.randn(4, 8)
    print(f"原始 FP32 Tensor: shape={fp32_tensor.shape}")

    scale_per_tensor = fp32_tensor.abs().max() / 127
    print(f"per-tensor scale: {scale_per_tensor:.6f}")

    scale_per_channel = fp32_tensor.abs().max(dim=1)[0] / 127
    print(f"per-channel scale: {scale_per_channel}")
    print()


def demo_dynamic_quantization():
    print("=" * 60)
    print("2. 动态量化 (最简单)")
    print("=" * 60)

    model = nn.Sequential(
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )

    print("--- 量化前 ---")
    for name, param in model.named_parameters():
        print(f"  {name}: dtype={param.dtype}, size={param.numel()}")
    fp32_size = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"  模型大小: {fp32_size / 1024:.2f} KB")

    model_dynamic = torch.quantization.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8
    )

    print("\n--- 动态量化后 ---")
    print(f"  模型类型: {model_dynamic}")
    print("  动态量化: 权重提前量化为 INT8, 激活值在推理时动态量化")
    print("  优点: 无需校准数据, 使用最简单")
    print("  缺点: 激活值动态量化有额外开销, 加速有限")
    print()


def demo_static_quantization():
    print("=" * 60)
    print("3. 静态量化 (需要校准)")
    print("=" * 60)

    class QuantizableModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.quant = torch.quantization.QuantStub()
            self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
            self.bn1 = nn.BatchNorm2d(32)
            self.relu1 = nn.ReLU()
            self.pool1 = nn.MaxPool2d(2)
            self.fc = nn.Linear(32 * 16 * 16, 10)
            self.dequant = torch.quantization.DeQuantStub()

        def forward(self, x):
            x = self.quant(x)
            x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            x = self.dequant(x)
            return x

        def fuse_model(self):
            torch.quantization.fuse_modules(self, ['conv1', 'bn1', 'relu1'], inplace=True)

    model = QuantizableModel()
    model.eval()
    model.fuse_model()

    print("--- Step 1: 融合模块 ---")
    print(f"  融合后: {model}")

    print("\n--- Step 2: 设置 qconfig ---")
    model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    print(f"  qconfig: {model.qconfig}")

    print("\n--- Step 3: prepare ---")
    torch.quantization.prepare(model, inplace=True)
    print("  插入观察者 (Observer), 收集激活值统计量")

    print("\n--- Step 4: 校准 ---")
    with torch.no_grad():
        for _ in range(10):
            model(torch.randn(4, 3, 32, 32))
    print("  用代表数据跑若干 batch, Observer 收集 min/max")

    print("\n--- Step 5: convert ---")
    torch.quantization.convert(model, inplace=True)
    print("  将 Observer 转换为量化算子")
    print(f"  量化后模型: {model}")
    print()


def demo_qat():
    print("=" * 60)
    print("4. 量化感知训练 (QAT)")
    print("=" * 60)

    class QATModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.quant = torch.quantization.QuantStub()
            self.fc1 = nn.Linear(784, 256)
            self.relu = nn.ReLU()
            self.fc2 = nn.Linear(256, 10)
            self.dequant = torch.quantization.DeQuantStub()

        def forward(self, x):
            x = self.quant(x)
            x = self.relu(self.fc1(x))
            x = self.fc2(x)
            x = self.dequant(x)
            return x

    model = QATModel()
    model.train()

    print("--- Step 1: 设置 QAT qconfig ---")
    model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
    print(f"  qconfig: {model.qconfig}")

    print("\n--- Step 2: prepare_qat ---")
    torch.quantization.prepare_qat(model, inplace=True)
    print("  插入 FakeQuantize 模块, 模拟量化误差")

    print("\n--- Step 3: 正常训练 ---")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for step in range(5):
        x = torch.randn(16, 784)
        y = torch.randint(0, 10, (16,))
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        print(f"  Step {step+1}: loss={loss.item():.4f}")

    print("\n--- Step 4: convert ---")
    model.eval()
    torch.quantization.convert(model, inplace=True)
    print("  训练完成后转换为真正的量化模型")
    print()


def demo_fuse_modules():
    print("=" * 60)
    print("5. 模块融合 (fuse_modules)")
    print("=" * 60)

    model = SimpleConvModel()
    model.eval()

    print("--- 融合前 ---")
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.BatchNorm2d, nn.ReLU)):
            print(f"  {name}: {module.__class__.__name__}")

    torch.quantization.fuse_modules(model, [['conv1', 'bn1', 'relu1'],
                                             ['conv2', 'bn2', 'relu2']], inplace=True)

    print("\n--- 融合后 ---")
    for name, module in model.named_modules():
        if module is not None:
            print(f"  {name}: {module.__class__.__name__}")

    print("\n融合的好处:")
    print("  1. Conv+BN 融合: BN 的参数吸收到 Conv 的权重中, 减少一次运算")
    print("  2. Conv+BN+ReLU 融合: 减少内存访问, 提高缓存命中率")
    print("  3. 量化时必须先融合再量化")
    print()


if __name__ == "__main__":
    demo_quantization_concepts()
    demo_dynamic_quantization()
    demo_static_quantization()
    demo_qat()
    demo_fuse_modules()
