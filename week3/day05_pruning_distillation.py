import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch.nn.functional as F
import copy


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def demo_unstructured_pruning():
    print("=" * 60)
    print("1. 非结构化剪枝")
    print("=" * 60)

    model = SimpleModel()
    module = model.fc1

    print("--- 剪枝前 ---")
    print(f"weight shape: {module.weight.shape}")
    print(f"非零元素: {(module.weight != 0).sum().item()}")
    print(f"参数量: {module.weight.numel()}")

    print("\n--- L1 非结构化剪枝 30% ---")
    prune.l1_unstructured(module, name='weight', amount=0.3)

    print(f"非零元素: {(module.weight != 0).sum().item()}")
    print(f"零元素: {(module.weight == 0).sum().item()}")
    print(f"稀疏率: {(module.weight == 0).float().mean().item():.2%}")

    print(f"\n--- 剪枝内部结构 ---")
    print(f"weight_orig 存在: {hasattr(module, 'weight_orig')}")
    print(f"weight_mask 存在: {hasattr(module, 'weight_mask')}")
    print(f"weight = weight_orig * weight_mask")

    print("\n--- 移除剪枝 re-parameterization (永久化) ---")
    prune.remove(module, 'weight')
    print(f"weight_orig 移除: {not hasattr(module, 'weight_orig')}")
    print(f"weight_mask 移除: {not hasattr(module, 'weight_mask')}")
    print(f"weight 已被永久修改, 零元素: {(module.weight == 0).sum().item()}")
    print()


def demo_structured_pruning():
    print("=" * 60)
    print("2. 结构化剪枝")
    print("=" * 60)

    model = SimpleModel()
    module = model.fc1

    print("--- L1 结构化剪枝 (按通道) ---")
    prune.ln_structured(module, name='weight', amount=0.3, n=2, dim=0)

    print(f"weight shape: {module.weight.shape}")
    print(f"被剪枝的输出通道 (整行零):")
    for i in range(module.weight.shape[0]):
        if (module.weight[i] == 0).all():
            print(f"  通道 {i}: 全部为零")

    prune.remove(module, 'weight')
    print()


def demo_global_pruning():
    print("=" * 60)
    print("3. 全局剪枝")
    print("=" * 60)

    model = SimpleModel()

    parameters_to_prune = (
        (model.fc1, 'weight'),
        (model.fc2, 'weight'),
        (model.fc3, 'weight'),
    )

    print("--- 全局 L1 剪枝 40% ---")
    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=0.4,
    )

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            sparsity = (module.weight == 0).float().mean().item()
            print(f"  {name}: 稀疏率={sparsity:.2%}")

    print("\n全局剪枝 vs 局部剪枝:")
    print("  局部: 每层独立剪相同比例, 可能剪掉重要层的太多权重")
    print("  全局: 跨层比较重要性, 整体剪指定比例, 更合理")
    print()


def demo_pruning_methods():
    print("=" * 60)
    print("4. 各种剪枝方法")
    print("=" * 60)

    model = SimpleModel()

    methods = [
        ("L1Unstructured", "按 L1 范数剪最不重要的权重", "非结构化"),
        ("RandomUnstructured", "随机剪枝 (基线)", "非结构化"),
        ("LnStructured", "按 Ln 范数剪整个通道", "结构化"),
        ("RandomStructured", "随机剪整个通道", "结构化"),
    ]

    for method_name, desc, category in methods:
        print(f"  {method_name}: {desc} ({category})")

    print("\n--- Lottery Ticket Hypothesis (彩票假设) ---")
    print("核心思想: 稠密网络中存在稀疏子网络 (winning ticket)")
    print("该子网络单独训练可以达到与稠密网络相当的性能")
    print("实践: Iterative Magnitude Pruning (IMP)")
    print("  1. 训练稠密网络")
    print("  2. 剪掉最小幅度的 p% 权重, 记录 mask")
    print("  3. 用原始初始化权重 + mask 重新训练")
    print("  4. 重复 2-3, 逐步增加 p")
    print()


class TeacherModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class StudentModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def demo_knowledge_distillation():
    print("=" * 60)
    print("5. 知识蒸馏")
    print("=" * 60)

    teacher = TeacherModel()
    student = StudentModel()

    teacher_params = sum(p.numel() for p in teacher.parameters())
    student_params = sum(p.numel() for p in student.parameters())
    print(f"教师模型参数量: {teacher_params:,}")
    print(f"学生模型参数量: {student_params:,}")
    print(f"压缩比: {teacher_params / student_params:.1f}x")

    print("\n--- 蒸馏损失函数 ---")
    print("L = α * L_soft + (1-α) * L_hard")
    print("L_soft = KL(softmax(s/T) || softmax(t/T)) * T²")
    print("L_hard = CrossEntropy(s, label)")
    print("T: 温度参数, T 越大软标签越平滑")

    x = torch.randn(8, 1, 28, 28)
    with torch.no_grad():
        teacher_logits = teacher(x)
    student_logits = student(x)
    labels = torch.randint(0, 10, (8,))

    T = 4.0
    alpha = 0.7

    soft_loss = F.kl_div(
        F.log_softmax(student_logits / T, dim=1),
        F.softmax(teacher_logits / T, dim=1),
        reduction='batchmean'
    ) * (T * T)

    hard_loss = F.cross_entropy(student_logits, labels)

    total_loss = alpha * soft_loss + (1 - alpha) * hard_loss

    print(f"\n示例计算:")
    print(f"  软标签损失: {soft_loss.item():.4f}")
    print(f"  硬标签损失: {hard_loss.item():.4f}")
    print(f"  总损失: {total_loss.item():.4f}")

    print("\n--- 温度 T 的影响 ---")
    logits = torch.tensor([[2.0, 1.0, 0.1]])
    for t in [1, 2, 4, 10]:
        probs = F.softmax(logits / t, dim=1)
        print(f"  T={t:>2}: {probs.detach().numpy().round(4)}")
    print("  T 越大, 概率分布越平滑, 包含更多类间关系信息")
    print()


def demo_distillation_training():
    print("=" * 60)
    print("6. 蒸馏训练完整示例")
    print("=" * 60)

    teacher = TeacherModel()
    teacher.eval()
    student = StudentModel()

    optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
    T = 4.0
    alpha = 0.7

    for step in range(10):
        x = torch.randn(16, 1, 28, 28)
        y = torch.randint(0, 10, (16,))

        with torch.no_grad():
            teacher_logits = teacher(x)

        student_logits = student(x)

        soft_loss = F.kl_div(
            F.log_softmax(student_logits / T, dim=1),
            F.softmax(teacher_logits / T, dim=1),
            reduction='batchmean'
        ) * (T * T)

        hard_loss = F.cross_entropy(student_logits, y)
        loss = alpha * soft_loss + (1 - alpha) * hard_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 3 == 0:
            print(f"  Step {step}: loss={loss.item():.4f}, soft={soft_loss.item():.4f}, hard={hard_loss.item():.4f}")

    print("\n蒸馏训练完成")
    print()


if __name__ == "__main__":
    demo_unstructured_pruning()
    demo_structured_pruning()
    demo_global_pruning()
    demo_pruning_methods()
    demo_knowledge_distillation()
    demo_distillation_training()
