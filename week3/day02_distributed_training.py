import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
import os


def demo_dp_vs_ddp_concept():
    print("=" * 60)
    print("1. DataParallel vs DistributedDataParallel 对比")
    print("=" * 60)

    comparison = [
        ("特性", "DataParallel (DP)", "DistributedDataParallel (DDP)"),
        ("进程模型", "单进程多线程", "多进程"),
        ("GIL 影响", "受 GIL 限制", "无 GIL 限制"),
        ("通信方式", "Parameter Server", "Ring All-Reduce"),
        ("负载均衡", "GPU:0 负载重", "各 GPU 均衡"),
        ("速度", "较慢", "较快"),
        ("推荐度", "已弃用", "推荐使用"),
        ("启动方式", "python train.py", "torchrun/torch.distributed.launch"),
    ]

    for row in comparison:
        print(f"  {row[0]:>12}: {row[1]:<30} | {row[2]}")
    print()


def demo_dp_usage():
    print("=" * 60)
    print("2. DataParallel 使用方式 (仅了解, 不推荐)")
    print("=" * 60)

    print("DataParallel 代码结构:")
    print("""
model = nn.DataParallel(model, device_ids=[0, 1, 2, 3])
# 使用方式与单卡完全相同
output = model(input)
loss = criterion(output, target)
loss.backward()
optimizer.step()
""")

    print("DP 内部流程:")
    print("1. 前向: scatter input → 各 GPU 独立前向 → gather output 到 GPU:0")
    print("2. Loss 在 GPU:0 计算")
    print("3. 反向: scatter gradient → 各 GPU 独立反向 → gather gradient 到 GPU:0")
    print("4. GPU:0 更新参数 → broadcast 到其他 GPU")
    print()


def demo_ddp_setup():
    print("=" * 60)
    print("3. DistributedDataParallel 完整设置")
    print("=" * 60)

    print("方式一: torchrun 启动 (推荐)")
    print("""
# 启动命令:
torchrun --nproc_per_node=4 train.py

# train.py 中:
import torch.distributed as dist

def setup():
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)

def cleanup():
    dist.destroy_process_group()
""")

    print("方式二: mp.spawn 启动")
    print("""
def main(rank, world_size):
    dist.init_process_group(
        backend='nccl',
        init_method='tcp://localhost:12355',
        world_size=world_size,
        rank=rank,
    )
    # ... 训练代码 ...

if __name__ == '__main__':
    world_size = torch.cuda.device_count()
    mp.spawn(main, args=(world_size,), nprocs=world_size)
""")
    print()


def demo_ddp_training_template():
    print("=" * 60)
    print("4. DDP 训练模板代码")
    print("=" * 60)

    code = '''
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

def train():
    # 1. 初始化
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)

    # 2. 模型包装
    model = MyModel().to(local_rank)
    model = DDP(model, device_ids=[local_rank])

    # 3. 数据加载 (使用 DistributedSampler)
    dataset = MyDataset()
    sampler = DistributedSampler(dataset)
    loader = DataLoader(dataset, batch_size=64, sampler=sampler)

    # 4. 训练循环
    for epoch in range(num_epochs):
        sampler.set_epoch(epoch)  # 重要! 保证每 epoch shuffle 不同
        for data, target in loader:
            data = data.to(local_rank)
            target = target.to(local_rank)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

    dist.destroy_process_group()
'''
    print(code)
    print()


def demo_distributed_sampler():
    print("=" * 60)
    print("5. DistributedSampler 原理")
    print("=" * 60)

    print("DistributedSampler 工作原理:")
    print("1. 将数据集索引均匀分给各进程")
    print("2. 每个进程只加载自己的数据分片")
    print("3. set_epoch(epoch) 改变随机种子, 保证每轮 shuffle 不同")
    print()

    print("--- 模拟 DistributedSampler ---")
    dataset_size = 100
    world_size = 4

    for rank in range(world_size):
        indices = list(range(dataset_size))
        per_rank = dataset_size // world_size
        start = rank * per_rank
        end = start + per_rank
        rank_indices = indices[start:end]
        print(f"  Rank {rank}: indices [{start}:{end}], 共 {len(rank_indices)} 样本")

    print("\n--- 与普通 DataLoader 的区别 ---")
    print("普通 DataLoader: 每个进程加载完整数据集 (数据重复)")
    print("DistributedSampler: 每个进程只加载 1/world_size 的数据 (数据不重复)")
    print()


def demo_ddp_communication():
    print("=" * 60)
    print("6. DDP 通信原语")
    print("=" * 60)

    print("常用通信原语:")
    print()
    primitives = [
        ("all_reduce", "所有进程的数据规约后广播给所有进程", "梯度同步"),
        ("broadcast", "一个进程的数据发送给所有进程", "参数初始化同步"),
        ("all_gather", "所有进程的数据收集后分发给所有进程", "收集各进程输出"),
        ("reduce_scatter", "规约后按 rank 分发结果", "DDP 内部梯度同步"),
        ("barrier", "所有进程同步等待", "确保所有进程到达同一点"),
        ("send/recv", "点对点通信", "模型并行"),
    ]

    for name, desc, usage in primitives:
        print(f"  {name:>15}: {desc}")
        print(f"  {'':>15}  用途: {usage}")
    print()

    print("--- Ring All-Reduce 原理 ---")
    print("假设 4 个 GPU, 梯度分 4 块:")
    print("1. Reduce-Scatter 阶段 (3 步):")
    print("   Step 1: GPU0→GPU1, GPU1→GPU2, GPU2→GPU3, GPU3→GPU0")
    print("   Step 2: 同上, 累加")
    print("   Step 3: 同上, 每个 GPU 拥有一块的完整规约结果")
    print("2. All-Gather 阶段 (3 步):")
    print("   每个 GPU 将自己的规约块广播给其他 GPU")
    print("总通信量: 2 * (N-1)/N * 数据量, 与 GPU 数量无关!")
    print()


if __name__ == "__main__":
    demo_dp_vs_ddp_concept()
    demo_dp_usage()
    demo_ddp_setup()
    demo_ddp_training_template()
    demo_distributed_sampler()
    demo_ddp_communication()
