import torch
import torch.nn as nn
import torch.nn.functional as F


def run_mock_interview():
    print("=" * 70)
    print("  PyTorch 全量知识点模拟面试")
    print("=" * 70)
    print()

    questions = {
        "核心 API 与数据结构": [
            {
                "q": "Tensor 的 stride 是什么？contiguous 有什么意义？",
                "a": "stride 表示每个维度上移动到下一个元素需要跳过的 storage 位置数。\n"
                     "contiguous 表示 stride 满足递推关系 stride[i]=stride[i+1]*size[i+1]。\n"
                     "非 contiguous 的 Tensor 不能直接 view，需要 contiguous() 复制数据或用 reshape()。\n"
                     "转置操作只改变 stride 不复制数据，所以转置后是非连续的。"
            },
            {
                "q": "view 和 reshape 的区别？",
                "a": "view: 不复制数据，要求 Tensor contiguous，否则报错。\n"
                     "reshape: 尽量不复制，非连续时自动 contiguous 后返回新 Tensor。\n"
                     "优先用 reshape，需要确保共享存储时用 view。"
            },
        ],
        "数据": [
            {
                "q": "collate_fn 的作用？什么时候需要自定义？",
                "a": "collate_fn 决定如何将多个样本组装成一个 batch。\n"
                     "默认行为: 自动 stack 为 Tensor (要求形状一致)。\n"
                     "需要自定义: 变长序列 (NLP padding)、不同尺寸图像、需要特殊处理。\n"
                     "示例: pad_sequence 做变长序列 padding。"
            },
            {
                "q": "pin_memory 的原理？",
                "a": "pin_memory 将数据分配在锁页 (非分页) 内存中。\n"
                     "好处: GPU DMA 可直接从锁页内存拷贝，速度更快。\n"
                     "配合: .to('cuda', non_blocking=True) 实现异步传输。\n"
                     "原理: 操作系统不会将锁页内存换出到磁盘，GPU 可直接访问。"
            },
            {
                "q": "WeightedRandomSampler 如何处理类别不均衡？",
                "a": "为每个样本分配权重 (通常为 1/class_count[label])。\n"
                     "少数类样本权重高，被采样概率大。\n"
                     "replacement=True 允许重复采样少数类。\n"
                     "效果: 每个 epoch 中各类别被采样的数量更均衡。"
            },
        ],
        "模型构建": [
            {
                "q": "nn.Module 的 __setattr__ 做了什么？",
                "a": "重写 __setattr__ 实现自动注册：\n"
                     "  nn.Parameter → _parameters 字典\n"
                     "  nn.Module → _modules 字典\n"
                     "  Tensor (非 Parameter) → _buffers 字典\n"
                     "  其他 → 普通属性\n"
                     "这就是 self.fc = nn.Linear(...) 后能自动管理参数的原因。"
            },
            {
                "q": "register_buffer 和 register_parameter 的区别？",
                "a": "register_parameter: 可学习参数，requires_grad=True，参与梯度计算。\n"
                     "register_buffer: 非学习张量，requires_grad=False，不参与梯度。\n"
                     "两者都出现在 state_dict 中。\n"
                     "典型: BN 的 running_mean/var 是 buffer，weight/bias 是 parameter。"
            },
            {
                "q": "state_dict 的结构？load_state_dict 的 strict 参数？",
                "a": "state_dict: OrderedDict，key 为模块路径 (如 '0.weight')，value 为 Tensor。\n"
                     "包含所有 parameters 和 persistent buffers。\n"
                     "strict=True: key 必须完全匹配，否则报错。\n"
                     "strict=False: 允许 missing_keys 和 unexpected_keys，迁移学习常用。"
            },
        ],
        "Autograd": [
            {
                "q": "如何自定义 autograd.Function？save_for_backward 的必要性？",
                "a": "继承 torch.autograd.Function，实现 static forward(ctx, *args) 和 backward(ctx, *grad_outputs)。\n"
                     "forward 中 ctx.save_for_backward(tensors) 保存反向需要的张量。\n"
                     "backward 中 ctx.saved_tensors 取出。\n"
                     "save_for_backward 必要性: 1) 内存管理 (自动释放) 2) 版本追踪 (检测 in-place) 3) 高阶导数支持。"
            },
            {
                "q": "叶子节点和非叶子节点的区别？retain_grad 的作用？",
                "a": "叶子节点: 直接创建的 requires_grad=True 的 Tensor，is_leaf=True。\n"
                     "非叶子节点: 由运算产生的 Tensor，is_leaf=False。\n"
                     "backward 后: 叶子节点的 .grad 保存梯度，非叶子节点默认不保存。\n"
                     "retain_grad(): 让非叶子节点也保存梯度，用于调试中间层梯度。"
            },
            {
                "q": "create_graph=True 的作用？应用场景？",
                "a": "create_graph=True: 保留反向传播的计算图，支持高阶导数。\n"
                     "默认 False: backward 后释放计算图，节省内存。\n"
                     "应用: 梯度惩罚 (WGAN-GP)、元学习 (MAML)、物理约束 (PINN)。\n"
                     "torch.autograd.grad(y, x, create_graph=True) 返回的梯度本身也有 grad_fn。"
            },
        ],
        "优化器与调度": [
            {
                "q": "为什么要 zero_grad()？梯度累加的原理和应用？",
                "a": "PyTorch 梯度默认累加 (grad += new_grad)，因为: 1) RNN 时间步累加 2) GAN 多次 backward。\n"
                     "不 zero_grad 会导致梯度无限累加，训练异常。\n"
                     "梯度累加技巧: loss /= accumulation_steps，每 N 步才 step+zero_grad。\n"
                     "效果: 模拟更大的 batch_size，适用于显存不足时。"
            },
            {
                "q": "Adam 和 SGD 的区别？AdamW 改进了什么？",
                "a": "SGD: 固定学习率，需要手动调 lr 和 momentum。\n"
                     "Adam: 自适应学习率 (一阶矩+二阶矩)，收敛快但可能泛化差。\n"
                     "AdamW: 修正了 Adam 的 weight decay 实现，解耦 lr 和 decay。\n"
                     "Adam 的 decay 加在梯度上 (与 lr 耦合)，AdamW 直接作用于参数。"
            },
        ],
        "分布式与混合精度": [
            {
                "q": "DDP 的 Ring All-Reduce 原理？",
                "a": "分两阶段: Reduce-Scatter + All-Gather。\n"
                     "Reduce-Scatter: 数据分 N 块，N 轮传递累加，每个 GPU 拥有一块的完整规约结果。\n"
                     "All-Gather: 每个 GPU 广播自己的规约块给其他 GPU。\n"
                     "总通信量: 2*(N-1)/N * 数据量，与 GPU 数量无关，带宽利用率均衡。\n"
                     "对比 DP 的 Parameter Server: 避免 GPU:0 瓶颈。"
            },
            {
                "q": "GradScaler 的工作流程？",
                "a": "1. scale(loss): 将 loss 乘以缩放因子 S，防止 FP16 梯度下溢。\n"
                     "2. backward(): 梯度也被放大 S 倍。\n"
                     "3. step(): 先 unscale (grad/S)，检查 inf/nan:\n"
                     "   - 正常: 执行 optimizer.step()\n"
                     "   - 异常: 跳过 step\n"
                     "4. update(): 调整 S (连续正常则增大，出现 inf 则减小)。"
            },
        ],
        "模型压缩与导出": [
            {
                "q": "量化的三种方式？QAT 和静态量化的区别？",
                "a": "动态量化: 权重提前量化为 INT8，激活推理时动态量化。最简单，无需校准。\n"
                     "静态量化: 权重和激活都提前量化，需要校准数据收集激活统计量。\n"
                     "QAT: 训练时插入 FakeQuantize 模拟量化误差，训练后转换为真正量化模型。\n"
                     "QAT 精度最高 (模型适应了量化误差)，但需要完整训练流程。"
            },
            {
                "q": "知识蒸馏的损失函数？温度参数的作用？",
                "a": "L = α * L_soft + (1-α) * L_hard\n"
                     "L_soft = KL(log_softmax(s/T) || softmax(t/T)) * T²\n"
                     "L_hard = CrossEntropy(s, label)\n"
                     "温度 T: 越大 softmax 输出越平滑，包含更多类间关系 (暗知识)。\n"
                     "T² 补偿: 因为 softmax(s/T) 的梯度比 softmax(s) 小 T² 倍。"
            },
            {
                "q": "TorchScript trace 和 script 的区别？",
                "a": "trace: 记录实际运算路径，不支持控制流 (if/for)。\n"
                     "  适用: 固定结构的模型 (CNN, Transformer)。\n"
                     "script: 分析 Python 代码，支持控制流。\n"
                     "  适用: 有 if/for 的模型，但只支持 Python 子集。\n"
                     "推荐: 先尝试 trace，失败再用 script。"
            },
        ],
        "部署与调试": [
            {
                "q": "ONNX 导出时 dynamic_axes 的作用？",
                "a": "dynamic_axes 指定哪些维度是动态的。\n"
                     "不指定: 所有维度固定为导出时的形状，推理时必须用相同形状。\n"
                     "指定: 如 {input: {0: batch_size}}，第 0 维可变，推理时支持不同 batch。\n"
                     "对 TensorRT: 动态形状需要指定 opt/min/max 范围。"
            },
            {
                "q": "如何排查梯度消失/爆炸？",
                "a": "1. register_full_backward_hook 监控各层梯度范数。\n"
                     "2. 梯度范数 < 1e-7 → 梯度消失，> 1000 → 梯度爆炸。\n"
                     "3. 检查: 激活函数 (Sigmoid 容易消失)、初始化 (Xavier vs Kaiming)、\n"
                     "   学习率 (太大爆炸)、网络深度 (太深消失)。\n"
                     "4. 解决: ReLU 替换 Sigmoid、Kaiming 初始化、梯度裁剪、残差连接、BN。"
            },
        ],
    }

    total = 0
    for category, qa_list in questions.items():
        print(f"\n{'─' * 70}")
        print(f"  📌 {category}")
        print(f"{'─' * 70}")
        for i, qa in enumerate(qa_list, 1):
            total += 1
            print(f"\n  Q{total}: {qa['q']}")
            print(f"  A: {qa['a']}")
            print()

    print(f"\n{'=' * 70}")
    print(f"  模拟面试完成! 共 {total} 道题")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    run_mock_interview()
