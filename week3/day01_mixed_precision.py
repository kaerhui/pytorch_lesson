import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
import time


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(784, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.features(x)
        return self.classifier(x)


def demo_fp32_training():
    print("=" * 60)
    print("1. 标准 FP32 训练")
    print("=" * 60)

    model = SimpleModel()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    x = torch.randn(64, 1, 28, 28)
    y = torch.randint(0, 10, (64,))

    start = time.time()
    for _ in range(50):
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
    elapsed = time.time() - start

    print(f"FP32 训练 50 步耗时: {elapsed:.3f}s")
    print(f"最终 loss: {loss.item():.4f}")
    print(f"参数 dtype: {next(model.parameters()).dtype}")
    print()


def demo_amp_training():
    print("=" * 60)
    print("2. 混合精度训练 (torch.cuda.amp)")
    print("=" * 60)

    if not torch.cuda.is_available():
        print("CUDA 不可用，展示 AMP 代码结构:")
        print("""
scaler = GradScaler()
for data, target in train_loader:
    optimizer.zero_grad()
    with autocast():
        output = model(data)
        loss = criterion(output, target)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
""")
        return

    device = torch.device('cuda')
    model = SimpleModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = GradScaler()

    x = torch.randn(64, 1, 28, 28, device=device)
    y = torch.randint(0, 10, (64,), device=device)

    start = time.time()
    for _ in range(50):
        optimizer.zero_grad()
        with autocast():
            output = model(x)
            loss = criterion(output, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    elapsed = time.time() - start

    print(f"AMP 训练 50 步耗时: {elapsed:.3f}s")
    print(f"最终 loss: {loss.item():.4f}")
    print(f"scaler scale factor: {scaler.get_scale()}")
    print()


def demo_grad_scaler_details():
    print("=" * 60)
    print("3. GradScaler 工作原理详解")
    print("=" * 60)

    print("GradScaler 工作流程:")
    print("1. scale(loss): 将 loss 乘以缩放因子 S")
    print("2. backward(): 梯度也被放大 S 倍, 防止 FP16 下溢")
    print("3. step(): 先 unscale 梯度 (grad/S), 检查 inf/nan")
    print("   - 如果梯度正常: 执行 optimizer.step()")
    print("   - 如果梯度异常: 跳过 step, 减小 S")
    print("4. update(): 栀据情况调整 S")
    print("   - 连续 N 步无 inf/nan: 增大 S")
    print("   - 出现 inf/nan: 减小 S")

    print("\n--- 手动模拟 GradScaler ---")
    scale = 2 ** 16
    print(f"初始 scale: {scale}")

    fake_grad = torch.tensor([1e-8, 2e-8, 3e-8])
    scaled_grad = fake_grad * scale
    print(f"原始梯度: {fake_grad}")
    print(f"缩放后梯度: {scaled_grad}")
    print(f"unscale 后: {scaled_grad / scale}")

    print("\n--- FP16 梯度下溢示例 ---")
    fp16_min = 2 ** (-14)
    print(f"FP16 最小正规数: {fp16_min:.2e}")
    print(f"小于此值的梯度会下溢为 0")
    small_grad = torch.tensor([1e-5, 1e-6, 1e-7])
    fp16_grad = small_grad.half()
    print(f"FP32 梯度: {small_grad}")
    print(f"FP16 梯度: {fp16_grad}")
    print()


def demo_autocast_dtypes():
    print("=" * 60)
    print("4. autocast 支持的操作与数据类型")
    print("=" * 60)

    print("autocast 自动选择精度的规则:")
    print("\nFP16 操作 (矩阵乘法类, 受益于 Tensor Core):")
    print("  - nn.Linear, nn.Conv2d, nn.GRU/LSTM")
    print("  - matmul, bmm, mm, baddbmm")
    print("  - einsum")
    print("\nFP32 操作 (需要精度的归约/softmax):")
    print("  - nn.BatchNorm, nn.LayerNorm")
    print("  - nn.CrossEntropyLoss, nn.MSELoss")
    print("  - softmax, log_softmax")
    print("  - sum, norm, var, mean (归约操作)")

    print("\n--- BF16 vs FP16 ---")
    print(f"{'':>15} {'FP16':>10} {'BF16':>10}")
    print(f"{'指数位':>15} {'5 bit':>10} {'8 bit':>10}")
    print(f"{'尾数位':>15} {'10 bit':>10} {'7 bit':>10}")
    print(f"{'表示范围':>15} {'较小':>10} {'同FP32':>10}")
    print(f"{'精度':>15} {'较高':>10} {'较低':>10}")
    print(f"{'需要Scaler':>15} {'是':>10} {'否':>10}")
    print(f"{'硬件要求':>15} {'Volta+':>10} {'Ampere+':>10}")
    print()


def demo_amp_gradient_accumulation():
    print("=" * 60)
    print("5. AMP + 梯度累加")
    print("=" * 60)

    if not torch.cuda.is_available():
        print("CUDA 不可用，展示代码结构:")
        print("""
scaler = GradScaler()
accumulation_steps = 4
optimizer.zero_grad()

for i, (data, target) in enumerate(loader):
    with autocast():
        output = model(data)
        loss = criterion(output, target) / accumulation_steps
    scaler.scale(loss).backward()

    if (i + 1) % accumulation_steps == 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
""")
        return

    device = torch.device('cuda')
    model = SimpleModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = GradScaler()

    accumulation_steps = 4
    optimizer.zero_grad()

    for step in range(8):
        x = torch.randn(16, 1, 28, 28, device=device)
        y = torch.randint(0, 10, (16,), device=device)

        with autocast():
            output = model(x)
            loss = criterion(output, y) / accumulation_steps
        scaler.scale(loss).backward()

        if (step + 1) % accumulation_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            print(f"  Step {(step+1)//accumulation_steps}: optimizer.step() 执行")

    print("AMP + 梯度累加完成")
    print()


if __name__ == "__main__":
    demo_fp32_training()
    demo_amp_training()
    demo_grad_scaler_details()
    demo_autocast_dtypes()
    demo_amp_gradient_accumulation()
