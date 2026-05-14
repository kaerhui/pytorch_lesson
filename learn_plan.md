PyTorch 学习计划
整体路线图

阶段	核心目标	对应岗位职责
第1周	数据流与训练闭环	数据标注规范、模型训练、代码习惯
第2周	Autograd & Module 源码级透析	算法设计、训练优化、框架精通
第3周	模型优化、分布式与工程化	模型压缩、多卡训练、稳定性
第4周	部署实战、多模态拓展与面试模拟	云边端部署、前沿探索、闭环完整
第1周：数据流与训练闭环
目标：写出工业级可复用的 DataLoader 和训练循环，讲清每个细节。

天数	学习主题	关键知识点	源码阅读（Python层）
1	Tensor 体系与计算图初步	Tensor 存储（Stride, Layout, Contiguous）、view/reshape 区别、device 管理
动态图执行逻辑	torch/tensor.py 关键方法：to, cuda, contiguous, view
2	Dataset 与 DataLoader 彻底精通	自定义 Dataset/IterableDataset
collate_fn 设计、num_workers 多进程机制
pin_memory 原理	torch/utils/data/dataset.py
torch/utils/data/dataloader.py 重点：_SingleProcessDataLoaderIter, _MultiProcessingDataLoaderIter
3	数据增强与预处理	torchvision.transforms 组合与自定义
GPU 加速预处理 (DALI 概念)
不均衡数据重采样	torch/utils/data/sampler.py(RandomSampler, WeightedRandomSampler)
4	训练循环基础块	model.train()/eval() 对 BN/Dropout 的影响
optimizer.zero_grad() 的必要性
loss.backward 与梯度累加	torch/nn/modules/batchnorm.py _NormBase的训练/推理逻辑
5	损失函数与度量	CrossEntropyLoss（含 LogSoftmax+NLLLoss）
BCEWithLogitsLoss (数值稳定)
自定义 loss 函数写法	torch/nn/modules/loss.py 中几个 loss 的 forward 实现
6	训练监控与可视化	TensorBoard 集成：SummaryWriter
记录 loss、权重直方图、模型图
GPU 利用率观察 (nvidia-smi)	-
7	阶段性项目：分类任务闭环	从数据集构建 → 模型定义（ResNet）→ 训练 → 保存 checkpoint → 测试，打包为脚本	完整流程回顾
第1周关键词清单
Tensor, stride, contiguous, view, reshape, Dataset, DataLoader, collate_fn, num_workers, pin_memory, sampler, transforms, Normalize, model.train, model.eval, BatchNorm, Dropout, zero_grad, backward, optimizer.step, CrossEntropyLoss, BCEWithLogitsLoss, SummaryWriter

第2周：模型构建与 Autograd 源码深度剖析
目标：触及 PyTorch 灵魂，读得懂 Module 和 autograd 的每一行核心代码。

天数	学习主题	关键知识点	源码阅读清单 (Python)
1	nn.Module 注册机制	__setattr__, register_buffer, register_parameter, children(), modules()
_parameters, _buffers, _modules 字典结构	torch/nn/modules/module.py 整篇为核心：__init__, _apply, train, eval, state_dict, load_state_dict
2	参数管理与状态字典	state_dict 与 load_state_dict 内部的遍历逻辑
_version 兼容性处理
__getattr__ 拦截	同上，深入 load_state_dict 的 strict=False 实现
3	自定义层与算子	用 nn.Module 实现任意层
nn.Parameter 与普通 Tensor 区别
参数初始化 (kaiming_uniform_等)	torch/nn/init.py 各初始化函数源码
4	Autograd 引擎：Function 类	如何手写 Function 实现自定义反向传播
forward (静态) 与 backward 签名
ctx.save_for_backward	torch/autograd/function.py 重点：Function, InplaceFunction, NestedIOFunction
5	计算图构建与执行	Tensor 的 .grad_fn 链
反向传播的拓扑排序执行
叶子节点与梯度累积	torch/autograd/variable.py(Variable已弃用，但逻辑在Tensor中)
torch/csrc/autograd/engine.cpp 中的 Engine::execute (可选C++了解)
6	高阶导数与梯度检查	torch.autograd.grad 使用
create_graph=True 作用
torch.autograd.profiler 分析	torch/autograd/__init__.py 中的 grad API
7	深入推理：梯度钩子与调试	register_hook 在梯度上做手脚
register_full_backward_hook 检查中间梯度
梯度消失/爆炸断点定位	module.py 中的 register_backward_hook 相关方法
第2周关键词清单
nn.Module, register_parameter, register_buffer, state_dict, load_state_dict, nn.Parameter, apply, train/eval, zero_grad, autograd.Function, ctx.save_for_backward, backward, grad_fn, leaf_tensor, retain_graph, create_graph, torch.autograd.grad, register_hook, backward_hook, profiler

第3周：模型优化、分布式与工程化
目标：具备多卡训练、混合精度、剪枝量化的实战经验，直接命中岗位“模型压缩、加速”要求。

天数	学习主题	关键知识点	源码/工具
1	混合精度训练	torch.cuda.amp 使用
GradScaler 防止梯度下溢
FP16/BF16 选择	torch/cuda/amp/autocast_mode.py
torch/cuda/amp/grad_scaler.py
2	分布式训练基础	DataParallel 工作原理（仅用于历史）
DistributedDataParallel 核心优势
进程组初始化 init_process_group	torch/nn/parallel/distributed.py 里 DistributedDataParallel 的构造与 forward
3	DDP 内部通信与同步	反向传播中 all-reduce 梯度的时机
Reduction 方式
no_sync 上下文	同上，阅读 _sync_params, reducer 部分
4	模型压缩：量化	量化基本概念：对称/非对称，per-tensor/per-channel
torch.quantization 静态量化、动态量化、QAT
torch.quantization.fuse_modules	torch/quantization/ 目录结构，torch/ao/quantization/ 新版路径
5	模型压缩：剪枝与蒸馏	非结构化剪枝 torch.nn.utils.prune
结构化剪枝
知识蒸馏逻辑 (软标签损失)	torch/nn/utils/prune.py 的 PruneContainer 等
6	模型优化工具链	TorchScript 导出 (torch.jit.trace/script)
ONNX 导出 torch.onnx.export
TensorRT 对接概念	torch/jit/_trace.py
torch/onnx/ 导出逻辑
7	工程化实践	配置文件管理 (yaml/argparse)
日志系统 (logging)
实验管理 (wandb/mlflow 概念)	-
第3周关键词清单
torch.cuda.amp, autocast, GradScaler, DataParallel, DistributedDataParallel, init_process_group, NCCL, all-reduce, no_sync, quantization, dynamic quant, QAT, fuse_modules, prune, lottery ticket hypothesis, knowledge distillation, TorchScript, torch.jit.trace, torch.jit.script, onnx.export, dynamic_axes, TensorRT, FP16/INT8

第4周：部署实战、多模态拓展与面试闭环模拟
目标：给出完整的边端部署演示，并展示对前沿多模态的探索。

天数	学习主题	关键知识点	源码/实践
1	ONNX Runtime 部署	ONNX 模型加载与推理 (CPU/CUDA)
输入输出绑定
自定义算子注册	onnxruntime 库使用，查看 torch.onnx 的符号化过程
2	边端推理实例	模拟一个“人员检测+OCR”流水线：YOLO 检测 → PyTorch 导出 ONNX → ONNX Runtime 推理
引入 TensorRT 加速对比	写一个完整脚本，包含前处理、推理、后处理
3	昇腾适配探索 (加分项)	了解 CANN/ACL 基本概念
MindSpore 与 PyTorch 转换经验
昇腾设备上的模型迁移流程	官方昇腾开发文档，torch_npu 包使用
4	多模态大模型应用	加载 Qwen-VL 或 GLM-4.5V 的 PyTorch 版本
进行简单图像问答推理
理解 ViT+SFT 架构	HuggingFace transformers 库，模型 forward 流向
5	数据闭环全流程	数据标注规范 → 数据集划分 → 难例挖掘策略 → 数据回流重训
与职位要求的对应	设计一个难例采集的 DataLoader 扩展
6	面试技术报告撰写	准备 3 分钟项目口述：突出 torch.onnx→TensorRT 加速比、DDP 训练细节、梯度排查案例	-
7	全量知识点模拟面试	覆盖所有关键词的 Q&A
源码理解的口头表述
边端部署踩坑集锦	-
第4周关键词清单
ONNX Runtime, IOBinding, TensorRT, torch2trt, CANN, ACL, MindSpore, 昇腾, Qwen-VL, GLM-4.5V, transformers, ViT, cross-attention, 难例挖掘, 数据回流, A/B测试, 灰度发布, model serving

🔥 全量关键词速查手册
1. 核心 API 与数据结构
Tensor, stride, layout, contiguous, view, reshape, device, cuda, cpu, dtype, requires_grad, grad, grad_fn, is_leaf

2. 数据
Dataset, DataLoader, IterableDataset, collate_fn, sampler, RandomSampler, WeightedRandomSampler, num_workers, pin_memory, transform, Normalize, Compose, ToTensor

3. 模型构建
nn.Module, parameters, buffers, register_parameter, register_buffer, state_dict, load_state_dict, train, eval, apply, to, zero_grad, nn.Sequential, nn.ModuleList, nn.Parameter, init

4. 层与算子
Conv2d, BatchNorm2d, Dropout, ReLU, Linear, MaxPool2d, AvgPool2d, Upsample, LSTM, Transformer, nn.Embedding

5. 损失函数
MSELoss, L1Loss, CrossEntropyLoss, BCEWithLogitsLoss, NLLLoss, SmoothL1Loss, CTCLoss

6. Autograd 引擎
autograd.Function, forward, backward, ctx.save_for_backward, backward, torch.autograd.grad, retain_graph, create_graph, hook, register_hook, register_backward_hook, profiler

7. 优化器与调度
Optimizer, SGD, Adam, AdamW, lr_scheduler, StepLR, CosineAnnealingLR, ReduceLROnPlateau, gradient clipping

8. 分布式与混合精度
DataParallel, DistributedDataParallel, init_process_group, NCCL, all_reduce, broadcast, barrier, autocast, GradScaler, bf16

9. 模型压缩与导出
quantization, dynamic quantization, static quantization, QAT, fuse_modules, torch.nn.utils.prune, TorchScript, torch.jit.trace, torch.jit.script, torch.onnx.export, dynamic_axes, opset_version, TensorRT, ONNX Runtime

10. 部署与落地
CANN, ACL, Atlas, MindSpore, 昇腾, torch_npu, model serving, A/B test, 灰度发布, 难例挖掘, 数据回流, Qwen-VL, GLM-4.5V, ViT, transformers

11. 工程与调试
logging, argparse, yaml, wandb, mlflow, nvidia-smi, pdb, TensorBoard, SummaryWriter, graph, histogram