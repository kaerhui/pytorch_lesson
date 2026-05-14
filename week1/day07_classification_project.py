import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
import os
import tempfile


def get_data_loaders(data_dir=None, batch_size=64, val_ratio=0.1):
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                             std=[0.2470, 0.2435, 0.2616]),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                             std=[0.2470, 0.2435, 0.2616]),
    ])

    if data_dir is None:
        data_dir = os.path.join(tempfile.gettempdir(), "cifar10_data")

    full_train = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_transform)
    val_size = int(len(full_train) * val_ratio)
    train_size = len(full_train) - val_size
    train_dataset, val_dataset = random_split(full_train, [train_size, val_size])
    val_dataset.dataset = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=test_transform)

    test_dataset = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    return train_loader, val_loader, test_loader


def create_model(num_classes=10, pretrained=False):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer,
                 scheduler=None, device='cpu', checkpoint_dir='checkpoints'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.best_val_acc = 0.0
        os.makedirs(checkpoint_dir, exist_ok=True)

    def train_epoch(self):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for data, target in self.train_loader:
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

            running_loss += loss.item() * data.size(0)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

        epoch_loss = running_loss / total
        epoch_acc = 100.0 * correct / total
        return epoch_loss, epoch_acc

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        for data, target in self.val_loader:
            data, target = data.to(self.device), target.to(self.device)
            output = self.model(data)
            loss = self.criterion(output, target)

            running_loss += loss.item() * data.size(0)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

        epoch_loss = running_loss / total
        epoch_acc = 100.0 * correct / total
        return epoch_loss, epoch_acc

    def save_checkpoint(self, epoch, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
        }
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        path = os.path.join(self.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')
        torch.save(checkpoint, path)
        print(f"  Checkpoint 已保存: {path}")

        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"  最佳模型已保存: {best_path}")

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
        print(f"Checkpoint 已加载: {path}, epoch={checkpoint['epoch']}")
        return checkpoint['epoch']

    def fit(self, num_epochs, start_epoch=0):
        for epoch in range(start_epoch, num_epochs):
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate()

            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc

            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch+1}/{num_epochs} | "
                  f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.1f}% | "
                  f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.1f}% | "
                  f"LR: {current_lr:.6f}"
                  f"{' *Best*' if is_best else ''}")

            if (epoch + 1) % 5 == 0 or is_best:
                self.save_checkpoint(epoch + 1, is_best)

        print(f"\n训练完成! 最佳验证准确率: {self.best_val_acc:.1f}%")

    @torch.no_grad()
    def test(self, test_loader):
        self.model.eval()
        correct = 0
        total = 0
        class_correct = [0] * 10
        class_total = [0] * 10

        for data, target in test_loader:
            data, target = data.to(self.device), target.to(self.device)
            output = self.model(data)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            for i in range(target.size(0)):
                label = target[i].item()
                class_correct[label] += (predicted[i] == label).item()
                class_total[label] += 1

        overall_acc = 100.0 * correct / total
        print(f"\n测试结果: 总准确率 {overall_acc:.1f}%")
        classes = ['plane', 'car', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']
        for i in range(10):
            acc = 100.0 * class_correct[i] / max(class_total[i], 1)
            print(f"  {classes[i]}: {acc:.1f}% ({class_correct[i]}/{class_total[i]})")

        return overall_acc


def main():
    print("=" * 60)
    print("第1周 阶段性项目: CIFAR-10 分类任务闭环")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    print("\n--- 步骤1: 数据准备 ---")
    train_loader, val_loader, test_loader = get_data_loaders(batch_size=64)
    print(f"训练集: {len(train_loader.dataset)} 样本")
    print(f"验证集: {len(val_loader.dataset)} 样本")
    print(f"测试集: {len(test_loader.dataset)} 样本")

    print("\n--- 步骤2: 模型定义 (ResNet18) ---")
    model = create_model(num_classes=10, pretrained=False)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")

    print("\n--- 步骤3: 训练配置 ---")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

    print("\n--- 步骤4: 开始训练 ---")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        checkpoint_dir=os.path.join(tempfile.gettempdir(), "cifar10_checkpoints"),
    )
    trainer.fit(num_epochs=10)

    print("\n--- 步骤5: 测试评估 ---")
    best_path = os.path.join(trainer.checkpoint_dir, 'best_model.pth')
    if os.path.exists(best_path):
        trainer.load_checkpoint(best_path)
    trainer.test(test_loader)

    print("\n--- 步骤6: 保存最终模型 ---")
    final_path = os.path.join(trainer.checkpoint_dir, 'final_model.pth')
    torch.save(model.state_dict(), final_path)
    print(f"模型权重已保存: {final_path}")

    print("\n--- 步骤7: 模型加载验证 ---")
    loaded_model = create_model(num_classes=10)
    loaded_model.load_state_dict(torch.load(final_path, weights_only=True))
    loaded_model = loaded_model.to(device)
    loaded_model.eval()
    sample = torch.randn(1, 3, 32, 32).to(device)
    with torch.no_grad():
        output = loaded_model(sample)
    print(f"加载模型推理测试: output shape={output.shape}, pred={output.argmax(1).item()}")
    print("\n闭环完成!")


if __name__ == "__main__":
    main()
