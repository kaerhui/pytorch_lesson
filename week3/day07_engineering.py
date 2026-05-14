import torch
import torch.nn as nn
import argparse
import logging
import yaml
import json
import os
import tempfile
from pathlib import Path
from datetime import datetime


def demo_argparse_config():
    print("=" * 60)
    print("1. argparse 命令行参数管理")
    print("=" * 60)

    parser = argparse.ArgumentParser(description='PyTorch Training')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--model', type=str, default='resnet18')
    parser.add_argument('--pretrained', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=str, default='./outputs')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--device', type=str, default='cuda')

    args = parser.parse_args([])

    print(f"训练配置:")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")
    print()


def demo_yaml_config():
    print("=" * 60)
    print("2. YAML 配置文件管理")
    print("=" * 60)

    config = {
        'model': {
            'name': 'resnet18',
            'num_classes': 10,
            'pretrained': True,
            'dropout': 0.3,
        },
        'training': {
            'epochs': 100,
            'batch_size': 64,
            'lr': 0.001,
            'weight_decay': 0.0001,
            'scheduler': {
                'type': 'cosine',
                'T_max': 100,
                'eta_min': 1e-6,
            },
            'gradient_clipping': 5.0,
            'accumulation_steps': 1,
        },
        'data': {
            'train_path': './data/train',
            'val_path': './data/val',
            'num_workers': 4,
            'pin_memory': True,
        },
        'logging': {
            'log_interval': 10,
            'save_interval': 5,
            'tensorboard': True,
        },
    }

    config_path = os.path.join(tempfile.gettempdir(), "config.yaml")
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

    print(f"配置文件已保存: {config_path}")

    with open(config_path, 'r') as f:
        loaded_config = yaml.safe_load(f)

    print(f"\n加载的配置:")
    print(yaml.dump(loaded_config, default_flow_style=False))

    print("--- 配置继承/覆盖模式 ---")
    base_config = {'lr': 0.001, 'batch_size': 64, 'epochs': 100}
    override = {'lr': 0.01, 'epochs': 50}
    final = {**base_config, **override}
    print(f"基础配置: {base_config}")
    print(f"覆盖配置: {override}")
    print(f"最终配置: {final}")
    print()


def demo_logging_system():
    print("=" * 60)
    print("3. 日志系统")
    print("=" * 60)

    log_dir = tempfile.gettempdir()
    log_file = os.path.join(log_dir, "training.log")

    logger = logging.getLogger('PyTorchTraining')
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info("训练开始")
    logger.info(f"模型: ResNet18, LR=0.001, Batch=64")
    logger.debug("详细调试信息 (只写入文件)")
    logger.warning("GPU 内存使用率 > 90%")
    logger.info("Epoch 1/100: loss=0.5432, acc=82.3%")

    print(f"\n日志文件: {log_file}")

    for h in logger.handlers[:]:
        logger.removeHandler(h)
        h.close()
    print()


def demo_experiment_tracking():
    print("=" * 60)
    print("4. 实验管理 (wandb / mlflow 概念)")
    print("=" * 60)

    print("--- wandb 使用方式 ---")
    print("""
import wandb

wandb.init(project="my-project", config={
    "lr": 0.001,
    "batch_size": 64,
    "epochs": 100,
})

for epoch in range(epochs):
    train_loss = train(...)
    val_loss = validate(...)

    wandb.log({
        "train_loss": train_loss,
        "val_loss": val_loss,
        "epoch": epoch,
    })

wandb.finish()
""")

    print("--- mlflow 使用方式 ---")
    print("""
import mlflow

mlflow.set_experiment("my-experiment")

with mlflow.start_run():
    mlflow.log_params({"lr": 0.001, "batch_size": 64})

    for epoch in range(epochs):
        train_loss = train(...)
        mlflow.log_metric("train_loss", train_loss, step=epoch)

    mlflow.pytorch.log_model(model, "model")
""")

    print("--- 轻量级实验跟踪 (JSON) ---")
    experiment = {
        'id': datetime.now().strftime('%Y%m%d_%H%M%S'),
        'config': {'lr': 0.001, 'model': 'resnet18'},
        'metrics': [
            {'epoch': 1, 'train_loss': 0.543, 'val_loss': 0.612, 'val_acc': 80.2},
            {'epoch': 2, 'train_loss': 0.421, 'val_loss': 0.498, 'val_acc': 83.5},
            {'epoch': 3, 'train_loss': 0.356, 'val_loss': 0.445, 'val_acc': 85.1},
        ],
    }

    exp_path = os.path.join(tempfile.gettempdir(), "experiment.json")
    with open(exp_path, 'w') as f:
        json.dump(experiment, f, indent=2)
    print(f"实验记录已保存: {exp_path}")
    print()


class TrainingPipeline:
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.get('device', 'cpu'))
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.best_metric = 0.0

    def setup(self):
        self.model = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 10),
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.get('lr', 1e-3),
            weight_decay=self.config.get('weight_decay', 1e-4),
        )

        self.criterion = nn.CrossEntropyLoss()

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        for _ in range(20):
            x = torch.randn(32, 784, device=self.device)
            y = torch.randint(0, 10, (32,), device=self.device)

            self.optimizer.zero_grad()
            output = self.model(x)
            loss = self.criterion(output, y)
            loss.backward()

            if self.config.get('gradient_clipping'):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['gradient_clipping']
                )

            self.optimizer.step()

            total_loss += loss.item() * x.size(0)
            _, pred = output.max(1)
            total += y.size(0)
            correct += pred.eq(y).sum().item()

        return total_loss / total, 100.0 * correct / total

    def save_checkpoint(self, epoch, path):
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_metric': self.best_metric,
            'config': self.config,
        }, path)


def demo_full_pipeline():
    print("=" * 60)
    print("5. 工程化训练 Pipeline 示例")
    print("=" * 60)

    config = {
        'lr': 1e-3,
        'weight_decay': 1e-4,
        'gradient_clipping': 5.0,
        'device': 'cpu',
        'save_dir': os.path.join(tempfile.gettempdir(), 'checkpoints'),
    }

    pipeline = TrainingPipeline(config)
    pipeline.setup()

    os.makedirs(config['save_dir'], exist_ok=True)

    for epoch in range(1, 6):
        loss, acc = pipeline.train_epoch(epoch)
        print(f"Epoch {epoch}: loss={loss:.4f}, acc={acc:.1f}%")

        if acc > pipeline.best_metric:
            pipeline.best_metric = acc
            path = os.path.join(config['save_dir'], 'best_model.pth')
            pipeline.save_checkpoint(epoch, path)
            print(f"  → 最佳模型已保存 (acc={acc:.1f}%)")

    print(f"\n训练完成, 最佳准确率: {pipeline.best_metric:.1f}%")
    print()


def demo_reproducibility():
    print("=" * 60)
    print("6. 可复现性设置")
    print("=" * 60)

    def set_seed(seed=42):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        import numpy as np
        np.random.seed(seed)
        import random
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    set_seed(42)
    a = torch.randn(3)

    set_seed(42)
    b = torch.randn(3)

    print(f"两次随机结果一致: {torch.equal(a, b)}")
    print(f"值: {a}")

    print("\n可复现性注意事项:")
    print("  1. 设置所有随机种子 (torch, numpy, random)")
    print("  2. cudnn.deterministic = True (可能降低性能)")
    print("  3. cudnn.benchmark = False (关闭自动调优)")
    print("  4. 多 GPU 训练难以完全复现 (通信顺序不确定)")
    print("  5. 某些操作本身不确定: Dropout, atomicAdd")
    print()


if __name__ == "__main__":
    demo_argparse_config()
    demo_yaml_config()
    demo_logging_system()
    demo_experiment_tracking()
    demo_full_pipeline()
    demo_reproducibility()
