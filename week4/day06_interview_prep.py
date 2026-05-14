import torch
import torch.nn as nn


def demo_project_presentation():
    print("=" * 60)
    print("1. 项目口述框架 (3 分钟)")
    print("=" * 60)

    print("--- 结构模板 ---")
    print()
    print("1. 项目背景 (20s)")
    print("   - 解决什么业务问题")
    print("   - 数据规模和特点")
    print("   - 性能指标要求")
    print()
    print("2. 技术方案 (60s)")
    print("   - 模型架构选择及理由")
    print("   - 训练策略 (数据增强, 损失函数, 优化器)")
    print("   - 部署方案 (ONNX/TensorRT/昇腾)")
    print()
    print("3. 难点与解决 (60s)")
    print("   - 遇到的核心问题 (1-2 个)")
    print("   - 分析过程和解决思路")
    print("   - 效果对比 (量化数据)")
    print()
    print("4. 成果与数据 (20s)")
    print("   - 关键指标提升")
    print("   - 业务价值")
    print()

    print("--- 示例口述 ---")
    print("""
"我负责了一个工业缺陷检测项目。数据集有 5 万张图像，10 类缺陷，
类别极度不均衡（最少类仅 50 张）。

技术方案上，我选了 ResNet50 + FPN 作为 backbone，用 Focal Loss
解决类别不均衡，配合 WeightedRandomSampler 做数据重采样。
训练用 DDP 4 卡并行，混合精度训练，总训练时间 8 小时。

最大的难点是部署加速。原始 PyTorch 模型推理延迟 45ms，
无法满足产线 30ms 的要求。我把模型导出 ONNX，用 TensorRT
FP16 优化后延迟降到 12ms，加速 3.7 倍。过程中遇到了
自定义算子 ONNX 不支持的问题，通过注册 ONNX 自定义算子解决。

最终模型 mAP 从 78% 提升到 91%，推理延迟 12ms 满足产线要求，
已部署到 3 条产线稳定运行 3 个月。"
""")
    print()


def demo_technical_highlights():
    print("=" * 60)
    print("2. 核心技术亮点准备")
    print("=" * 60)

    print("--- 亮点一: torch.onnx → TensorRT 加速 ---")
    print()
    print("关键数据:")
    print("  PyTorch FP32: 45ms")
    print("  ONNX Runtime FP32: 35ms")
    print("  TensorRT FP16: 12ms")
    print("  加速比: 3.7x")
    print()
    print("关键步骤:")
    print("  1. torch.onnx.export 导出 ONNX")
    print("  2. trtexec --fp16 编译 engine")
    print("  3. 处理自定义算子兼容性")
    print("  4. INT8 校准 (如需进一步加速)")
    print()

    print("--- 亮点二: DDP 训练细节 ---")
    print()
    print("关键数据:")
    print("  单卡训练: 32 小时")
    print("  4 卡 DDP: 8.6 小时")
    print("  加速比: 3.7x (接近线性)")
    print()
    print("关键配置:")
    print("  - DistributedSampler + set_epoch")
    print("  - bucket_cap_mb=25")
    print("  - gradient accumulation = 2 (模拟更大 batch)")
    print("  - SyncBatchNorm (小 batch size 时)")
    print()

    print("--- 亮点三: 梯度排查案例 ---")
    print()
    print("问题: 训练到 epoch 20 后 loss 不再下降")
    print("排查步骤:")
    print("  1. register_full_backward_hook 监控各层梯度范数")
    print("  2. 发现第 15 层后梯度范数 < 1e-7 (梯度消失)")
    print("  3. 原因: Sigmoid 激活 + Xavier 初始化 → 深层梯度消失")
    print("  4. 解决: Sigmoid → ReLU, Xavier → Kaiming 初始化")
    print("  5. 效果: 梯度范数恢复正常, 训练收敛")
    print()


def demo_source_code_understanding():
    print("=" * 60)
    print("3. 源码理解口头表述")
    print("=" * 60)

    print("--- nn.Module.__setattr__ ---")
    print()
    print("口述要点:")
    print("  'nn.Module 重写了 __setattr__，当给模块赋值属性时，")
    print("   会根据值的类型自动分类：')
    print("   - nn.Parameter → 存入 _parameters 字典')
    print("   - nn.Module → 存入 _modules 字典")
    print("   - Tensor (非 Parameter) → 通过 register_buffer 存入 _buffers")
    print("   - 其他 → 普通属性")
    print("   这就是为什么 self.fc = nn.Linear(...) 后能自动管理参数。'")
    print()

    print("--- autograd.Function ---")
    print()
    print("口述要点:")
    print("  'autograd.Function 是 PyTorch 自动求导的基石。")
    print("   每个计算节点都是 Function 的实例，包含 forward 和 backward。")
    print("   forward 时通过 ctx.save_for_backward 保存反向传播需要的张量，')
    print("   backward 时从 ctx.saved_tensors 取出，计算梯度。")
    print("   save_for_backward 而非直接赋值是因为：')
    print("   1. 内存管理：backward 后自动释放")
    print("   2. 版本追踪：检测 in-place 修改")
    print("   3. 支持高阶导数'")
    print()

    print("--- DDP all-reduce ---")
    print()
    print("口述要点:")
    print("  'DDP 使用 Ring All-Reduce 做梯度同步。')
    print("   每个 GPU 只和相邻两个 GPU 通信，带宽利用率均衡。")
    print("   分为 Reduce-Scatter 和 All-Gather 两个阶段。")
    print("   DDP 还做了优化：将参数梯度分桶 (bucket)，')
    print("   每个 bucket 就绪后立即触发 all-reduce，')
    print("   与后续层的反向计算重叠执行，最大化效率。'")
    print()


def demo_deployment_pitfalls():
    print("=" * 60)
    print("4. 边端部署踩坑集锦")
    print("=" * 60)

    pitfalls = [
        {
            'problem': 'ONNX 导出动态形状失败',
            'cause': '未指定 dynamic_axes',
            'solution': 'torch.onnx.export 时指定 dynamic_axes={input: {0: batch}}',
        },
        {
            'problem': 'TensorRT 精度下降严重',
            'cause': 'FP16 对某些层精度敏感',
            'solution': '对敏感层设置 FP32 精度: layer.precision = trt.float32',
        },
        {
            'problem': 'ONNX Runtime 推理结果与 PyTorch 不一致',
            'cause': 'opset_version 太低或算子实现差异',
            'solution': '升级 opset_version, 逐层对比输出定位差异',
        },
        {
            'problem': '自定义算子 ONNX 不支持',
            'cause': 'PyTorch 自定义算子没有 ONNX 符号化',
            'solution': '注册 ONNX 自定义算子或用标准算子替代',
        },
        {
            'problem': 'INT8 量化后精度下降 > 3%',
            'cause': '校准数据不具代表性',
            'solution': '增加校准数据量, 使用 per-channel 量化',
        },
        {
            'problem': '多 batch 推理 OOM',
            'cause': 'ONNX Runtime 默认分配最大形状内存',
            'solution': '使用 IOBinding 手动管理内存, 或固定 batch_size',
        },
    ]

    for i, pitfall in enumerate(pitfalls, 1):
        print(f"踩坑 {i}: {pitfall['problem']}")
        print(f"  原因: {pitfall['cause']}")
        print(f"  解决: {pitfall['solution']}")
        print()


def demo_interview_qa_practice():
    print("=" * 60)
    print("5. 面试 Q&A 练习")
    print("=" * 60)

    qa_pairs = [
        ("PyTorch 动态图和静态图的区别?",
         "动态图 (Define-by-Run): 前向时实时构建计算图, 灵活, 易调试。PyTorch 默认。\n"
         "静态图 (Define-and-Run): 先定义图再执行, 优化空间大, 部署友好。TensorFlow 1.x。\n"
         "PyTorch 也可通过 TorchScript 转为静态图用于部署。"),

        ("DataLoader 的 num_workers 怎么设置?",
         "num_workers 控制数据加载的子进程数。\n"
         "0: 主进程加载, 简单但慢。\n"
         "一般设为 CPU 核心数的 1/4 到全部, 常用 4-8。\n"
         "过多会导致进程切换开销和内存压力。\n"
         "配合 pin_memory=True 可加速 CPU→GPU 数据传输。"),

        ("model.train() 和 model.eval() 的区别?",
         "train(): BN 使用当前 batch 统计量并更新 running_mean/var; Dropout 随机丢弃。\n"
         "eval(): BN 使用 running_mean/var (全局统计量); Dropout 不丢弃。\n"
         "忘记切换会导致: eval 时用 train 的 BN (统计量不稳定) 或 train 时用 eval 的 BN (不更新统计量)。"),

        ("CrossEntropyLoss 内部做了什么?",
         "CrossEntropyLoss = LogSoftmax + NLLLoss\n"
         "1. LogSoftmax: log(exp(x_i) / Σexp(x_j)) = x_i - log(Σexp(x_j))\n"
         "   使用 log-sum-exp 技巧避免数值溢出。\n"
         "2. NLLLoss: -log_softmax[target]\n"
         "比 Sigmoid+BCE 更稳定, 因为合并计算避免了中间步骤的精度损失。"),

        ("DDP 和 DP 的区别?",
         "DP: 单进程多线程, 受 GIL 限制, GPU:0 负载不均衡, Parameter Server 通信。\n"
         "DDP: 多进程, 无 GIL, 负载均衡, Ring All-Reduce 通信效率高。\n"
         "DDP 在反向传播时梯度同步与计算重叠, 速度显著快于 DP。\n"
         "DP 已弃用, 推荐使用 DDP。"),

        ("混合精度训练的原理?",
         "前向用 FP16 加速 (Tensor Core), 反向用 FP32 保精度。\n"
         "GradScaler 防止梯度下溢: 放大 loss → backward → 缩小梯度 → step。\n"
         "autocast 自动选择操作精度: 矩阵乘法用 FP16, 归约操作用 FP32。\n"
         "BF16 不需要 Scaler (指数位与 FP32 相同, 不会下溢)。"),
    ]

    for q, a in qa_pairs:
        print(f"Q: {q}")
        print(f"A: {a}")
        print()


if __name__ == "__main__":
    demo_project_presentation()
    demo_technical_highlights()
    demo_source_code_understanding()
    demo_deployment_pitfalls()
    demo_interview_qa_practice()
