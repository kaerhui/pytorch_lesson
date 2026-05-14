import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
import numpy as np
from PIL import Image


class DummyImageDataset(Dataset):
    def __init__(self, num_samples=200, transform=None):
        self.num_samples = num_samples
        self.transform = transform
        self.labels = torch.randint(0, 10, (num_samples,))

    def __getitem__(self, idx):
        img = Image.fromarray(np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8))
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        return img, self.labels[idx]

    def __len__(self):
        return self.num_samples


class GaussianNoise:
    def __init__(self, mean=0.0, std=0.1):
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        return tensor + torch.randn_like(tensor) * self.std + self.mean

    def __repr__(self):
        return f"GaussianNoise(mean={self.mean}, std={self.std})"


class RandomErasing:
    def __init__(self, p=0.5, scale=(0.02, 0.33)):
        self.p = p
        self.scale = scale

    def __call__(self, tensor):
        if torch.rand(1).item() > self.p:
            return tensor
        c, h, w = tensor.shape
        area = h * w
        target_area = area * np.random.uniform(*self.scale)
        aspect = np.random.uniform(0.3, 3.33)
        rh = int(round(np.sqrt(target_area * aspect)))
        rw = int(round(np.sqrt(target_area / aspect)))
        rh = min(rh, h)
        rw = min(rw, w)
        y = np.random.randint(0, h - rh + 1)
        x = np.random.randint(0, w - rw + 1)
        tensor[:, y:y+rh, x:x+rw] = torch.rand(c, rh, rw)
        return tensor


def demo_transforms_compose():
    print("=" * 60)
    print("1. torchvision.transforms 组合使用")
    print("=" * 60)

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(32, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(40),
        transforms.CenterCrop(32),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = DummyImageDataset(100, transform=train_transform)
    val_dataset = DummyImageDataset(50, transform=val_transform)

    img, label = train_dataset[0]
    print(f"训练样本: shape={img.shape}, label={label}")
    print(f"归一化后范围: min={img.min():.3f}, max={img.max():.3f}")

    img_v, label_v = val_dataset[0]
    print(f"验证样本: shape={img_v.shape}, label={label_v}")
    print()


def demo_custom_transforms():
    print("=" * 60)
    print("2. 自定义 Transform")
    print("=" * 60)

    transform = transforms.Compose([
        transforms.ToTensor(),
        GaussianNoise(mean=0.0, std=0.05),
        RandomErasing(p=0.5),
    ])

    dataset = DummyImageDataset(50, transform=transform)
    img, label = dataset[0]
    print(f"添加噪声和擦除后: shape={img.shape}")
    print(f"值范围: min={img.min():.3f}, max={img.max():.3f}")
    print(f"Transform pipeline: {transform}")
    print()


def demo_normalize_details():
    print("=" * 60)
    print("3. Normalize 原理详解")
    print("=" * 60)

    t = torch.rand(3, 32, 32)
    print(f"归一化前: mean={t.mean():.4f}, std={t.std():.4f}")

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    normalize = transforms.Normalize(mean=mean, std=std)
    t_norm = normalize(t)

    print(f"归一化后: mean={t_norm.mean():.4f}, std={t_norm.std():.4f}")

    print("\n手动计算验证:")
    for c in range(3):
        ch_mean = t[c].mean().item()
        ch_std = t[c].std().item()
        normalized = (t[c] - mean[c]) / std[c]
        print(f"  通道{c}: 原始mean={ch_mean:.4f}, 归一化后mean={normalized.mean():.4f}")
    print()


def demo_weighted_sampler():
    print("=" * 60)
    print("4. 不均衡数据重采样 (WeightedRandomSampler)")
    print("=" * 60)

    num_samples = 1000
    labels = torch.cat([torch.zeros(800), torch.ones(150), torch.full((50,), 2)]).long()
    print(f"类别分布: 0类={800}, 1类={150}, 2类={50}")

    class_counts = torch.bincount(labels).float()
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=num_samples,
        replacement=True
    )

    sampled_indices = list(sampler)
    sampled_labels = labels[sampled_indices]
    sampled_counts = torch.bincount(sampled_labels)
    print(f"采样后分布: 0类={sampled_counts[0]}, 1类={sampled_counts[1]}, 2类={sampled_counts[2]}")
    print("采样后各类别数量更均衡")
    print()


def demo_transforms_on_tensor():
    print("=" * 60)
    print("5. 纯 Tensor 级别的增强（不依赖 PIL）")
    print("=" * 60)

    t = torch.rand(3, 32, 32)

    flipped = torch.flip(t, [2])
    print(f"水平翻转: {t.shape} -> {flipped.shape}")

    cropped = t[:, 4:28, 4:28]
    print(f"中心裁剪: {t.shape} -> {cropped.shape}")

    noise = t + torch.randn_like(t) * 0.1
    print(f"添加高斯噪声: 噪声范围 ~ N(0, 0.1)")

    mixed = 0.7 * t + 0.3 * torch.rand_like(t)
    print(f"Mixup 风格混合: 0.7*原图 + 0.3*随机")
    print()


if __name__ == "__main__":
    demo_transforms_compose()
    demo_custom_transforms()
    demo_normalize_details()
    demo_weighted_sampler()
    demo_transforms_on_tensor()
