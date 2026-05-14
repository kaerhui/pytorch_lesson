import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.dropout(torch.relu(self.bn1(self.fc1(x))))
        x = torch.relu(self.bn2(self.fc2(x)))
        x = self.fc3(x)
        return x


def create_dummy_data():
    train_data = torch.randn(1000, 1, 28, 28)
    train_labels = torch.randint(0, 10, (1000,))
    val_data = torch.randn(200, 1, 28, 28)
    val_labels = torch.randint(0, 10, (200,))

    train_dataset = TensorDataset(train_data, train_labels)
    val_dataset = TensorDataset(val_data, val_labels)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64)
    return train_loader, val_loader


def demo_train_eval_mode():
    print("=" * 60)
    print("1. model.train() vs model.eval() 对 BN/Dropout 的影响")
    print("=" * 60)

    model = SimpleModel()
    x = torch.randn(4, 1, 28, 28)

    model.train()
    out_train1 = model(x)
    out_train2 = model(x)
    print(f"训练模式: 两次前向结果是否相同: {torch.equal(out_train1, out_train2)}")
    print("  (Dropout 随机丢弃, 每次不同)")

    model.eval()
    out_eval1 = model(x)
    out_eval2 = model(x)
    print(f"评估模式: 两次前向结果是否相同: {torch.equal(out_eval1, out_eval2)}")
    print("  (Dropout 关闭, BN 用 running stats, 结果确定)")

    print("\n--- BatchNorm running stats ---")
    print(f"running_mean: {model.bn1.running_mean[:5]}")
    print(f"running_var: {model.bn1.running_var[:5]}")
    print(f"num_batches_tracked: {model.bn1.num_batches_tracked}")
    print()


def demo_zero_grad_necessity():
    print("=" * 60)
    print("2. optimizer.zero_grad() 的必要性")
    print("=" * 60)

    model = nn.Linear(10, 2)
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(4, 10)
    y = torch.randint(0, 2, (4,))

    loss1 = criterion(model(x), y)
    loss1.backward()
    grad_after_first = model.weight.grad.clone()
    print(f"第一次 backward 后梯度范数: {grad_after_first.norm():.4f}")

    loss2 = criterion(model(x), y)
    loss2.backward()
    grad_accumulated = model.weight.grad.clone()
    print(f"不 zero_grad 第二次 backward 后梯度范数: {grad_accumulated.norm():.4f}")
    print(f"梯度是否累加: {not torch.equal(grad_after_first, grad_accumulated)}")

    optimizer.zero_grad()
    loss3 = criterion(model(x), y)
    loss3.backward()
    grad_after_zero = model.weight.grad.clone()
    print(f"zero_grad 后 backward 梯度范数: {grad_after_zero.norm():.4f}")
    print(f"与第一次梯度范数接近: {torch.isclose(grad_after_first.norm(), grad_after_zero.norm(), atol=1e-3)}")
    print()


def demo_gradient_accumulation():
    print("=" * 60)
    print("3. 梯度累加技巧（模拟更大 batch_size）")
    print("=" * 60)

    model = SimpleModel()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    train_loader, _ = create_dummy_data()
    accumulation_steps = 4
    optimizer.zero_grad()

    for i, (data, target) in enumerate(train_loader):
        output = model(data)
        loss = criterion(output, target) / accumulation_steps
        loss.backward()

        if (i + 1) % accumulation_steps == 0:
            print(f"Step {(i+1)//accumulation_steps}: 执行 optimizer.step(), 累加了 {accumulation_steps} 个batch的梯度")
            optimizer.step()
            optimizer.zero_grad()

        if i >= accumulation_steps * 2 - 1:
            break
    print()


def demo_full_training_loop():
    print("=" * 60)
    print("4. 完整训练循环")
    print("=" * 60)

    model = SimpleModel()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    train_loader, val_loader = create_dummy_data()

    for epoch in range(3):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for data, target in train_loader:
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * data.size(0)
            _, predicted = output.max(1)
            train_total += target.size(0)
            train_correct += predicted.eq(target).sum().item()

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for data, target in val_loader:
                output = model(data)
                loss = criterion(output, target)

                val_loss += loss.item() * data.size(0)
                _, predicted = output.max(1)
                val_total += target.size(0)
                val_correct += predicted.eq(target).sum().item()

        print(f"Epoch {epoch+1}: "
              f"Train Loss={train_loss/train_total:.4f}, Acc={100*train_correct/train_total:.1f}% | "
              f"Val Loss={val_loss/val_total:.4f}, Acc={100*val_correct/val_total:.1f}%")
    print()


if __name__ == "__main__":
    demo_train_eval_mode()
    demo_zero_grad_necessity()
    demo_gradient_accumulation()
    demo_full_training_loop()
