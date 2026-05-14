import torch
import torch.nn as nn


def demo_ddp_sync_mechanism():
    print("=" * 60)
    print("1. DDP 梯度同步时机")
    print("=" * 60)

    print("DDP 梯度同步策略:")
    print()
    print("方式一: 默认行为 — 反向传播时自动同步")
    print("  每个 bucket 的梯度就绪后立即触发 all-reduce")
    print("  与后续层的反向计算重叠执行 (overlap)")
    print()
    print("方式二: no_sync — 延迟同步")
    print("  在 no_sync 上下文内, 梯度只在本地累积")
    print("  退出 no_sync 后的第一次 backward 触发 all-reduce")
    print()
    print("方式三: 梯度累加 + 延迟同步")
    print("  适用于模拟更大 batch_size 的场景")
    print()


def demo_no_sync():
    print("=" * 60)
    print("2. no_sync 上下文详解")
    print("=" * 60)

    print("no_sync 使用场景:")
    print()
    print("场景一: 梯度累加 (模拟大 batch)")
    print("""
accumulation_steps = 4
for i, (data, target) in enumerate(loader):
    if i % accumulation_steps != 0:
        # 不做 all-reduce, 梯度本地累加
        with model.no_sync():
            output = model(data)
            loss = criterion(output, target) / accumulation_steps
            loss.backward()
    else:
        # 触发 all-reduce
        output = model(data)
        loss = criterion(output, target) / accumulation_steps
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
""")

    print("场景二: 跨节点延迟同步 (节省通信开销)")
    print("""
# 每 N 步同步一次
sync_interval = 8
for i, (data, target) in enumerate(loader):
    if i % sync_interval != sync_interval - 1:
        with model.no_sync():
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
    else:
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
""")
    print()


def demo_bucket_mechanism():
    print("=" * 60)
    print("3. Bucket 机制详解")
    print("=" * 60)

    print("DDP 将参数按逆序分组为多个 bucket:")
    print()
    print("  Bucket 0: [layer4.weight, layer4.bias]        ← 最先就绪")
    print("  Bucket 1: [layer3.weight, layer3.bias]")
    print("  Bucket 2: [layer2.weight, layer2.bias]")
    print("  Bucket 3: [layer1.weight, layer1.bias]        ← 最后就绪")
    print()
    print("为什么逆序?")
    print("  反向传播从后往前, 后面的层梯度先算完")
    print("  逆序分组使得 bucket 按就绪顺序触发 all-reduce")
    print("  最大化计算与通信的重叠")
    print()

    print("--- bucket_cap_mb 参数 ---")
    print("  默认值: 25 MB")
    print("  较大的 bucket: 减少 all-reduce 次数, 但延迟更高")
    print("  较小的 bucket: 更早开始通信, 但 all-reduce 次数多")
    print()

    model = nn.Sequential(
        nn.Linear(100, 50),
        nn.ReLU(),
        nn.Linear(50, 20),
        nn.ReLU(),
        nn.Linear(20, 10),
    )

    total_params = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"模型参数总大小: {total_params / 1024 / 1024:.2f} MB")

    bucket_cap_mb = 25
    num_buckets = max(1, total_params / 1024 / 1024 / bucket_cap_mb)
    print(f"默认 bucket 数量 (约): {int(num_buckets) + 1}")
    print()


def demo_sync_primitives():
    print("=" * 60)
    print("4. 分布式同步原语实践")
    print("=" * 60)

    print("注意: 以下代码需要在分布式环境下运行")
    print()

    print("--- all_reduce ---")
    print("""
# 所有进程的梯度求和后广播
dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
""")

    print("--- broadcast ---")
    print("""
# rank 0 的数据广播给所有进程
dist.broadcast(tensor, src=0)
""")

    print("--- all_gather ---")
    print("""
# 收集所有进程的数据
gather_list = [torch.zeros_like(tensor) for _ in range(world_size)]
dist.all_gather(gather_list, tensor)
""")

    print("--- barrier ---")
    print("""
# 所有进程在此同步
dist.barrier()
""")

    print("--- reduce_scatter ---")
    print("""
# 规约后按 rank 分发
output = torch.zeros(chunk_size)
dist.reduce_scatter(output, input_list)
""")
    print()


def demo_ddp_best_practices():
    print("=" * 60)
    print("5. DDP 最佳实践")
    print("=" * 60)

    practices = [
        ("1. 使用 DistributedSampler",
         "确保每个 GPU 拿到不同的数据分片, set_epoch(epoch) 保证 shuffle"),
        ("2. 模型初始化同步",
         "DDP 构造时会自动 broadcast rank0 的参数, 无需手动同步"),
        ("3. BN 同步",
         "DDP 默认各 GPU 独立计算 BN 统计量; 需要 SyncBN 时:\n"
         "  model = nn.SyncBatchNorm.convert_sync_batchnorm(model)"),
        ("4. checkpoint 保存",
         "只在 rank 0 保存, 避免多进程写冲突:\n"
         "  if rank == 0: torch.save(model.module.state_dict(), path)"),
        ("5. 指标聚合",
         "验证时用 dist.all_reduce 聚合各 GPU 的指标"),
        ("6. 避免死锁",
         "确保所有进程的 all-reduce/barrier 调用一致"),
        ("7. 梯度裁剪",
         "在 DDP 中, 梯度裁剪应在 backward 之后、step 之前:\n"
         "  loss.backward()\n"
         "  torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)\n"
         "  optimizer.step()"),
    ]

    for title, detail in practices:
        print(f"\n{title}")
        print(f"  {detail}")
    print()


def demo_gradient_sync_verification():
    print("=" * 60)
    print("6. 验证梯度同步正确性")
    print("=" * 60)

    print("验证方法:")
    print()
    print("方法一: 单卡 vs 多卡 loss 一致性")
    print("  用相同数据在单卡和 DDP 上训练, loss 应完全一致")
    print()
    print("方法二: 检查梯度范数")
    print("""
# 各 rank 打印梯度范数, 应该相同
for name, param in model.named_parameters():
    if param.grad is not None:
        grad_norm = param.grad.norm().item()
        print(f"Rank {rank}: {name} grad_norm = {grad_norm}")
""")
    print("方法三: 梯度数值验证")
    print("""
# 各 rank 收集梯度后比较
grads = [torch.zeros_like(param.grad) for _ in range(world_size)]
dist.all_gather(grads, param.grad)
# 检查所有 rank 的梯度是否一致
for g in grads[1:]:
    assert torch.equal(grads[0], g), "梯度不一致!"
""")
    print()


if __name__ == "__main__":
    demo_ddp_sync_mechanism()
    demo_no_sync()
    demo_bucket_mechanism()
    demo_sync_primitives()
    demo_ddp_best_practices()
    demo_gradient_sync_verification()
