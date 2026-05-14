import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset
import numpy as np


class SimpleDataset(Dataset):
    def __init__(self, num_samples=100):
        self.data = torch.randn(num_samples, 3, 32, 32)
        self.labels = torch.randint(0, 10, (num_samples,))

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

    def __len__(self):
        return len(self.data)


class CustomDataset(Dataset):
    def __init__(self, csv_path=None):
        if csv_path is None:
            self.features = torch.randn(200, 10)
            self.labels = (self.features[:, 0] > 0).long()
        else:
            data = np.loadtxt(csv_path, delimiter=',')
            self.features = torch.from_numpy(data[:, :-1]).float()
            self.labels = torch.from_numpy(data[:, -1]).long()

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

    def __len__(self):
        return len(self.features)


class StreamDataset(IterableDataset):
    def __init__(self, data_source):
        self.data_source = data_source

    def __iter__(self):
        for item in self.data_source:
            yield item


def demo_basic_dataloader():
    print("=" * 60)
    print("1. 基本 Dataset 与 DataLoader")
    print("=" * 60)

    dataset = SimpleDataset(num_samples=100)
    print(f"数据集大小: {len(dataset)}")
    print(f"单个样本形状: data={dataset[0][0].shape}, label={dataset[0][1].shape}")

    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    for batch_idx, (data, labels) in enumerate(loader):
        print(f"Batch {batch_idx}: data={data.shape}, labels={labels.shape}")
        if batch_idx >= 2:
            break
    print()


def demo_custom_collate():
    print("=" * 60)
    print("2. 自定义 collate_fn（变长序列处理）")
    print("=" * 60)

    class VarLenDataset(Dataset):
        def __init__(self):
            self.sequences = [torch.randn(torch.randint(5, 20, (1,)).item(), 8) for _ in range(20)]
            self.labels = torch.randint(0, 3, (20,))

        def __getitem__(self, idx):
            return self.sequences[idx], self.labels[idx]

        def __len__(self):
            return len(self.sequences)

    def pad_collate(batch):
        sequences = [item[0] for item in batch]
        labels = [item[1] for item in batch]
        lengths = torch.tensor([len(seq) for seq in sequences])
        padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        return padded, torch.tensor(labels), lengths

    dataset = VarLenDataset()
    loader = DataLoader(dataset, batch_size=4, collate_fn=pad_collate)

    for padded, labels, lengths in loader:
        print(f"Padded sequences: {padded.shape}")
        print(f"Labels: {labels}")
        print(f"Original lengths: {lengths}")
        break
    print()


def demo_num_workers():
    print("=" * 60)
    print("3. num_workers 对加载速度的影响")
    print("=" * 60)

    import time

    dataset = SimpleDataset(num_samples=500)

    for nw in [0, 2, 4]:
        loader = DataLoader(dataset, batch_size=32, num_workers=nw)
        start = time.time()
        for _ in loader:
            pass
        elapsed = time.time() - start
        print(f"num_workers={nw}: 耗时 {elapsed:.3f}s")
    print()


def demo_pin_memory():
    print("=" * 60)
    print("4. pin_memory 原理演示")
    print("=" * 60)

    dataset = SimpleDataset(num_samples=200)

    loader_no_pin = DataLoader(dataset, batch_size=32, pin_memory=False)
    loader_pin = DataLoader(dataset, batch_size=32, pin_memory=True)

    if torch.cuda.is_available():
        import time

        for name, loader in [("no_pin_memory", loader_no_pin), ("pin_memory", loader_pin)]:
            start = time.time()
            for data, _ in loader:
                data = data.to('cuda', non_blocking=True)
            elapsed = time.time() - start
            print(f"{name}: 耗时 {elapsed:.4f}s")
    else:
        print("CUDA 不可用，仅展示 pin_memory=True 的 DataLoader 创建")
        for data, _ in loader_pin:
            print(f"Batch shape: {data.shape}, is_pinned: {data.is_pinned()}")
            break
    print()


def demo_iterable_dataset():
    print("=" * 60)
    print("5. IterableDataset 流式加载")
    print("=" * 60)

    def data_generator():
        for i in range(50):
            yield torch.randn(10), i % 5

    dataset = StreamDataset(data_generator())
    loader = DataLoader(dataset, batch_size=8)

    for batch_data, batch_labels in loader:
        print(f"Streamed batch: data={batch_data.shape}, labels={batch_labels.shape}")
        break
    print()


if __name__ == "__main__":
    demo_basic_dataloader()
    demo_custom_collate()
    demo_num_workers()
    demo_pin_memory()
    demo_iterable_dataset()
