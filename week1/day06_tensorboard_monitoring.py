import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import os
import tempfile


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def demo_tensorboard_scalars():
    print("=" * 60)
    print("1. TensorBoard 记录标量 (Loss, Accuracy, LR)")
    print("=" * 60)

    log_dir = os.path.join(tempfile.gettempdir(), "pytorch_learn_week1_day06")
    writer = SummaryWriter(log_dir)

    for step in range(100):
        train_loss = 1.0 * (0.99 ** step) + 0.01 * torch.randn(1).item()
        val_loss = 1.1 * (0.98 ** step) + 0.02 * torch.randn(1).item()
        train_acc = min(0.95, 0.5 + 0.005 * step + 0.01 * torch.randn(1).item())
        lr = 0.001 * (0.95 ** (step // 20))

        writer.add_scalar('Loss/train', train_loss, step)
        writer.add_scalar('Loss/val', val_loss, step)
        writer.add_scalar('Accuracy/train', train_acc, step)
        writer.add_scalar('Learning_Rate', lr, step)

    writer.close()
    print(f"标量数据已写入: {log_dir}")
    print("运行命令查看: tensorboard --logdir=" + log_dir)
    print()


def demo_tensorboard_histograms():
    print("=" * 60)
    print("2. TensorBoard 记录权重/梯度直方图")
    print("=" * 60)

    log_dir = os.path.join(tempfile.gettempdir(), "pytorch_learn_week1_day06_hist")
    writer = SummaryWriter(log_dir)

    model = SimpleModel()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for step in range(50):
        x = torch.randn(32, 1, 28, 28)
        y = torch.randint(0, 10, (32,))

        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()

        for name, param in model.named_parameters():
            writer.add_histogram(f'Weights/{name}', param, step)
            if param.grad is not None:
                writer.add_histogram(f'Gradients/{name}', param.grad, step)
                writer.add_scalar(f'GradNorm/{name}', param.grad.norm(), step)

        optimizer.step()

    writer.close()
    print(f"直方图数据已写入: {log_dir}")
    print()


def demo_tensorboard_graph():
    print("=" * 60)
    print("3. TensorBoard 记录模型图")
    print("=" * 60)

    log_dir = os.path.join(tempfile.gettempdir(), "pytorch_learn_week1_day06_graph")
    writer = SummaryWriter(log_dir)

    model = SimpleModel()
    sample_input = torch.randn(1, 1, 28, 28)
    writer.add_graph(model, sample_input)

    writer.close()
    print(f"模型图已写入: {log_dir}")
    print()


def demo_tensorboard_images():
    print("=" * 60)
    print("4. TensorBoard 记录图像")
    print("=" * 60)

    log_dir = os.path.join(tempfile.gettempdir(), "pytorch_learn_week1_day06_images")
    writer = SummaryWriter(log_dir)

    images = torch.randn(16, 3, 32, 32)
    writer.add_images('sample_images', images, 0)

    single_img = torch.randn(3, 64, 64)
    writer.add_image('single_image', single_img, 0)

    writer.close()
    print(f"图像数据已写入: {log_dir}")
    print()


def demo_gradient_monitoring():
    print("=" * 60)
    print("5. 梯度监控与异常检测")
    print("=" * 60)

    model = SimpleModel()
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(32, 1, 28, 28)
    y = torch.randint(0, 10, (32,))

    output = model(x)
    loss = criterion(output, y)
    loss.backward()

    print("各层梯度范数:")
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            weight_norm = param.norm().item()
            ratio = grad_norm / (weight_norm + 1e-8)
            status = "正常"
            if grad_norm > 100:
                status = "⚠️ 梯度爆炸"
            elif grad_norm < 1e-7:
                status = "⚠️ 梯度消失"
            print(f"  {name}: grad_norm={grad_norm:.6f}, weight_norm={weight_norm:.4f}, ratio={ratio:.6f} [{status}]")

    print("\n--- 梯度裁剪 ---")
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    print("clip_grad_norm_ 后:")
    for name, param in model.named_parameters():
        if param.grad is not None:
            print(f"  {name}: grad_norm={param.grad.norm().item():.6f}")
    print()


def demo_training_with_logging():
    print("=" * 60)
    print("6. 完整训练 + TensorBoard 日志")
    print("=" * 60)

    log_dir = os.path.join(tempfile.gettempdir(), "pytorch_learn_week1_day06_full")
    writer = SummaryWriter(log_dir)

    model = SimpleModel()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(5):
        model.train()
        total_loss = 0
        for step in range(20):
            x = torch.randn(32, 1, 28, 28)
            y = torch.randint(0, 10, (32,))

            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item()
            global_step = epoch * 20 + step
            writer.add_scalar('Loss/train_step', loss.item(), global_step)

        avg_loss = total_loss / 20
        writer.add_scalar('Loss/train_epoch', avg_loss, epoch)

        for name, param in model.named_parameters():
            writer.add_histogram(f'Params/{name}', param, epoch)

        print(f"Epoch {epoch+1}: loss={avg_loss:.4f}")

    sample_input = torch.randn(1, 1, 28, 28)
    writer.add_graph(model, sample_input)
    writer.close()
    print(f"\n完整日志已写入: {log_dir}")
    print()


if __name__ == "__main__":
    demo_tensorboard_scalars()
    demo_tensorboard_histograms()
    demo_tensorboard_graph()
    demo_tensorboard_images()
    demo_gradient_monitoring()
    demo_training_with_logging()
