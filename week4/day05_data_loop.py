import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from collections import defaultdict


class HardSampleTracker:
    def __init__(self, confidence_threshold=0.3, loss_threshold=None):
        self.confidence_threshold = confidence_threshold
        self.loss_threshold = loss_threshold
        self.hard_samples = []
        self.sample_stats = defaultdict(lambda: {'losses': [], 'confidences': []})

    def update(self, indices, losses, confidences, data=None):
        for i, idx in enumerate(indices):
            self.sample_stats[idx]['losses'].append(losses[i])
            self.sample_stats[idx]['confidences'].append(confidences[i])

            is_hard = confidences[i] < self.confidence_threshold
            if self.loss_threshold is not None:
                is_hard = is_hard or losses[i] > self.loss_threshold

            if is_hard and data is not None:
                self.hard_samples.append({
                    'index': idx,
                    'loss': losses[i],
                    'confidence': confidences[i],
                    'data': data[i] if data is not None else None,
                })

    def get_hard_indices(self, top_k=None):
        sorted_samples = sorted(
            self.sample_stats.items(),
            key=lambda x: np.mean(x[1]['confidences'])
        )
        if top_k:
            sorted_samples = sorted_samples[:top_k]
        return [idx for idx, _ in sorted_samples]

    def get_statistics(self):
        total = len(self.sample_stats)
        hard_count = sum(
            1 for stats in self.sample_stats.values()
            if np.mean(stats['confidences']) < self.confidence_threshold
        )
        return {
            'total_samples': total,
            'hard_samples': hard_count,
            'hard_ratio': hard_count / max(total, 1),
        }


class CurriculumDataset(Dataset):
    def __init__(self, num_samples=1000, num_features=784, num_classes=10):
        self.data = torch.randn(num_samples, num_features)
        self.labels = torch.randint(0, num_classes, (num_samples,))
        self.difficulty = torch.rand(num_samples)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx], self.difficulty[idx]

    def __len__(self):
        return len(self.data)


def demo_hard_sample_mining():
    print("=" * 60)
    print("1. 难例挖掘策略")
    print("=" * 60)

    print("--- 难例定义 ---")
    print("1. 低置信度样本: 模型预测不确定")
    print("2. 高损失样本: 模型预测错误")
    print("3. 边界样本: 靠近决策边界")
    print("4. 长尾样本: 稀有类别样本")
    print()

    tracker = HardSampleTracker(confidence_threshold=0.3, loss_threshold=2.0)

    num_samples = 100
    for step in range(10):
        indices = np.arange(num_samples)
        losses = np.random.exponential(1.0, num_samples)
        confidences = np.random.beta(2, 1, num_samples)

        tracker.update(indices, losses, confidences)

    stats = tracker.get_statistics()
    print(f"统计信息:")
    print(f"  总样本数: {stats['total_samples']}")
    print(f"  难例数量: {stats['hard_samples']}")
    print(f"  难例比例: {stats['hard_ratio']:.2%}")

    hard_indices = tracker.get_hard_indices(top_k=10)
    print(f"\nTop-10 难例索引: {hard_indices}")
    print()


def demo_data_loop():
    print("=" * 60)
    print("2. 数据闭环全流程")
    print("=" * 60)

    print("完整数据闭环:")
    print()
    print("  ┌─────────────┐")
    print("  │  数据标注    │ ← 标注规范/半自动标注")
    print("  └──────┬──────┘")
    print("         ↓")
    print("  ┌─────────────┐")
    print("  │  数据集划分  │ ← 训练/验证/测试")
    print("  └──────┬──────┘")
    print("         ↓")
    print("  ┌─────────────┐")
    print("  │  模型训练    │ ← 训练/调优")
    print("  └──────┬──────┘")
    print("         ↓")
    print("  ┌─────────────┐")
    print("  │  模型评估    │ ← 线上/离线评估")
    print("  └──────┬──────┘")
    print("         ↓")
    print("  ┌─────────────┐")
    print("  │  难例挖掘    │ ← 低置信度/高损失")
    print("  └──────┬──────┘")
    print("         ↓")
    print("  ┌─────────────┐")
    print("  │  数据回流    │ ← 重新标注/补充数据")
    print("  └──────┬──────┘")
    print("         ↓")
    print("     (回到数据标注)")
    print()

    print("--- 数据标注规范 ---")
    print("  1. 标注指南文档化")
    print("  2. 多人标注 + 一致性检查")
    print("  3. 困难样本标注规则")
    print("  4. 标注质量抽检")
    print()


def demo_active_learning():
    print("=" * 60)
    print("3. 主动学习策略")
    print("=" * 60)

    print("--- 主动学习框架 ---")
    print()
    print("1. 不确定性采样 (Uncertainty Sampling)")
    print("   选择模型最不确定的样本标注")
    print("   - 最小置信度: 1 - max(P(y|x))")
    print("   - 熵: -Σ P(y|x) log P(y|x))")
    print("   - 边缘: P(y1|x) - P(y2|x)")
    print()
    print("2. 多样性采样 (Diversity Sampling)")
    print("   选择与已标注数据差异大的样本")
    print("   - K-Means 聚类中心")
    print("   - 特征空间最远点")
    print()
    print("3. 混合策略")
    print("   不确定性 + 多样性加权")
    print()

    class ActiveLearningSelector:
        def __init__(self, model, unlabeled_pool, budget=100):
            self.model = model
            self.unlabeled_pool = unlabeled_pool
            self.budget = budget

        def select_by_uncertainty(self):
            self.model.eval()
            uncertainties = []
            with torch.no_grad():
                for data in self.unlabeled_pool:
                    output = self.model(data)
                    probs = F.softmax(output, dim=1)
                    entropy = -(probs * probs.log()).sum(dim=1)
                    uncertainties.append(entropy)

            all_uncertainties = torch.cat(uncertainties)
            _, top_indices = all_uncertainties.topk(self.budget)
            return top_indices.tolist()

    print("ActiveLearningSelector 已定义")
    print("  核心逻辑: 选择模型最不确定的样本优先标注")
    print()


def demo_hard_sample_dataloader():
    print("=" * 60)
    print("4. 难例采集 DataLoader 扩展")
    print("=" * 60)

    class HardSampleDataLoader:
        def __init__(self, dataset, batch_size=32, confidence_threshold=0.3):
            self.dataset = dataset
            self.batch_size = batch_size
            self.confidence_threshold = confidence_threshold
            self.hard_samples = []
            self.sample_weights = torch.ones(len(dataset))

        def update_weights(self, model):
            model.eval()
            with torch.no_grad():
                for i in range(0, len(self.dataset), self.batch_size):
                    batch_data = []
                    batch_indices = []
                    for j in range(i, min(i + self.batch_size, len(self.dataset))):
                        data, label, _ = self.dataset[j]
                        batch_data.append(data)
                        batch_indices.append(j)

                    data_batch = torch.stack(batch_data)
                    output = model(data_batch)
                    confidence = F.softmax(output, dim=1).max(1)[0]

                    for k, idx in enumerate(batch_indices):
                        conf = confidence[k].item()
                        if conf < self.confidence_threshold:
                            self.hard_samples.append(idx)
                            self.sample_weights[idx] = 2.0
                        else:
                            self.sample_weights[idx] = 1.0

        def get_weighted_sampler(self):
            from torch.utils.data import WeightedRandomSampler
            return WeightedRandomSampler(
                weights=self.sample_weights,
                num_samples=len(self.dataset),
                replacement=True,
            )

    dataset = CurriculumDataset(num_samples=200)
    hard_loader = HardSampleDataLoader(dataset, batch_size=32, confidence_threshold=0.3)

    model = nn.Sequential(nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10))
    hard_loader.update_weights(model)

    print(f"难例数量: {len(hard_loader.hard_samples)}")
    print(f"权重范围: [{hard_loader.sample_weights.min():.1f}, {hard_loader.sample_weights.max():.1f}]")
    print(f"加权采样器已创建, 难例被采样的概率翻倍")
    print()


def demo_ab_testing():
    print("=" * 60)
    print("5. A/B 测试与灰度发布")
    print("=" * 60)

    print("--- A/B 测试 ---")
    print()
    print("模型上线流程:")
    print("  1. 离线评估: 测试集指标达标")
    print("  2. A/B 测试: 线上小流量对比")
    print("     - 实验组: 新模型 (5% 流量)")
    print("     - 对照组: 旧模型 (95% 流量)")
    print("  3. 指标对比: 准确率/延迟/业务指标")
    print("  4. 统计显著性: p-value < 0.05")
    print("  5. 全量上线: 逐步扩大流量")
    print()

    print("--- 灰度发布 ---")
    print()
    print("流量分配策略:")
    stages = [
        ("Stage 1", "1%", "观察稳定性"),
        ("Stage 2", "5%", "A/B 测试"),
        ("Stage 3", "20%", "扩大验证"),
        ("Stage 4", "50%", "半量对比"),
        ("Stage 5", "100%", "全量上线"),
    ]
    for stage, traffic, desc in stages:
        print(f"  {stage}: {traffic:>5} 流量 — {desc}")

    print()
    print("--- 回滚策略 ---")
    print("  1. 自动回滚: 错误率超过阈值")
    print("  2. 手动回滚: 发现异常人工干预")
    print("  3. 特征开关: 按用户/地区控制")
    print()


def demo_model_serving():
    print("=" * 60)
    print("6. Model Serving 概念")
    print("=" * 60)

    print("--- 常用 Serving 框架 ---")
    frameworks = [
        ("TorchServe", "PyTorch 官方, 支持 ONNX/TorchScript", "PyTorch 生态"),
        ("Triton Inference Server", "NVIDIA, 多框架支持", "GPU 推理"),
        ("TF Serving", "TensorFlow 官方", "TF 生态"),
        ("FastAPI + ONNX RT", "轻量级, 自定义灵活", "小规模部署"),
    ]

    print(f"  {'框架':>25} | {'特点':<30} | {'适用场景'}")
    for name, desc, scenario in frameworks:
        print(f"  {name:>25} | {desc:<30} | {scenario}")

    print("\n--- Serving 关键指标 ---")
    metrics = [
        ("延迟 (Latency)", "P50/P95/P99 延迟, 单位 ms"),
        ("吞吐 (Throughput)", "QPS (Queries Per Second)"),
        ("可用性 (Availability)", "SLA 99.9% 等"),
        ("GPU 利用率", "显存使用率, 计算利用率"),
    ]
    for name, desc in metrics:
        print(f"  {name}: {desc}")

    print("\n--- 优化技巧 ---")
    print("  1. 动态 batching: 累积请求后批量推理")
    print("  2. 模型预热: 首次推理前 warmup")
    print("  3. 多实例: 多个模型副本负载均衡")
    print("  4. 请求优先级: 重要请求优先处理")
    print()


if __name__ == "__main__":
    demo_hard_sample_mining()
    demo_data_loop()
    demo_active_learning()
    demo_hard_sample_dataloader()
    demo_ab_testing()
    demo_model_serving()
