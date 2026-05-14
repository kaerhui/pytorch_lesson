import torch
import torch.nn as nn
import numpy as np


def demo_ascend_concepts():
    print("=" * 60)
    print("1. 昇腾 AI 生态基本概念")
    print("=" * 60)

    print("--- 昇腾硬件 ---")
    print("  Ascend 310: 推理芯片, 8 TOPS (FP16)")
    print("  Ascend 910: 训练芯片, 256 TOPS (FP16)")
    print("  Atlas 200 DK: 开发者套件")
    print("  Atlas 300I/T: 服务器推理/训练卡")
    print()

    print("--- 软件栈 ---")
    stack = [
        ("应用层", "MindX SDK, MindSpore, PyTorch"),
        ("框架层", "MindSpore, torch_npu"),
        ("算子层", "CANN 算子库 (AscendC)"),
        ("编译层", "ATC (Ascend Tensor Compiler)"),
        ("运行层", "ACL (Ascend Computing Language)"),
        ("驱动层", "HCCS, RoCE"),
    ]

    for layer, desc in stack:
        print(f"  {layer}: {desc}")
    print()


def demo_cann_workflow():
    print("=" * 60)
    print("2. CANN 模型部署流程")
    print("=" * 60)

    print("--- 完整流程 ---")
    print()
    print("Step 1: PyTorch 模型导出 ONNX")
    print("  torch.onnx.export(model, input, 'model.onnx')")
    print()
    print("Step 2: ATC 编译为 .om 模型")
    print("  atc --model=model.onnx \\")
    print("      --framework=5 \\")
    print("      --output=model \\")
    print("      --input_shape='input:1,3,224,224' \\")
    print("      --soc_version=Ascend310")
    print()
    print("Step 3: ACL 推理")
    print("  1. 初始化 ACL 资源")
    print("  2. 加载 .om 模型")
    print("  3. 准备输入数据 (Device 内存)")
    print("  4. 执行推理")
    print("  5. 获取输出结果")
    print("  6. 释放资源")
    print()

    print("--- ATC 编译选项 ---")
    options = [
        ("--framework", "5=ONNX, 0=Caffe, 3=MindSpore"),
        ("--soc_version", "Ascend310, Ascend310P, Ascend910"),
        ("--input_shape", "指定输入形状"),
        ("--output_type", "输出数据类型"),
        ("--precision_mode", "allow_mix_precision, force_fp16 等"),
        ("--insert_op_conf", "AIPP 预处理配置"),
    ]
    for opt, desc in options:
        print(f"  {opt}: {desc}")
    print()


def demo_torch_npu():
    print("=" * 60)
    print("3. torch_npu 使用方式")
    print("=" * 60)

    print("torch_npu 让 PyTorch 可以直接在昇腾设备上运行:")
    print()
    print("安装:")
    print("  pip install torch-npu")
    print()
    print("使用:")
    print("""
import torch
import torch_npu

# 设备管理 (与 CUDA 类似)
device = torch.device("npu:0")
x = torch.randn(3, 3).to(device)

# 模型迁移
model = model.to(device)

# 训练/推理与 CUDA 完全一致
output = model(x)
loss = criterion(output, target)
loss.backward()
optimizer.step()
""")

    print("--- CUDA → NPU 迁移检查清单 ---")
    checklist = [
        ("torch.cuda → torch.npu", "设备 API 替换"),
        (".cuda() → .npu()", "设备转移替换"),
        ("CUDAExecutionProvider → 不需要", "ONNX Runtime 在昇腾上用 ACL"),
        ("nccl backend → hccl backend", "分布式通信后端"),
        ("CUDA 算子 → AscendC 算子", "自定义算子需重写"),
        ("cuDNN → CANN 算子库", "底层算子库替换"),
    ]
    for item, desc in checklist:
        print(f"  {item}: {desc}")
    print()


def demo_mindspore_conversion():
    print("=" * 60)
    print("4. MindSpore 与 PyTorch 转换")
    print("=" * 60)

    print("--- 转换工具 ---")
    print()
    print("方式一: MindSpore 官方转换工具")
    print("  msadapter: 将 PyTorch 代码转为 MindSpore")
    print("  import mindspore as ms")
    print("  from msadapter.pytorch import nn, optim")
    print()
    print("方式二: ONNX 中间格式")
    print("  PyTorch → ONNX → MindSpore")
    print("  import mindspore as ms")
    print("  model = ms.load('model.onnx')")
    print()
    print("方式三: 手动转换")
    print("  1. 对齐模型结构")
    print("  2. 转换权重 (state_dict key 映射)")
    print("  3. 验证输出一致性")
    print()

    print("--- 权重转换示例 ---")
    print("""
# PyTorch state_dict → MindSpore parameter dict
pt_state = torch.load('model.pth')

ms_params = {}
for key, value in pt_state.items():
    ms_key = key.replace('.', '.')  # 可能需要 key 映射
    ms_params[ms_key] = ms.Parameter(ms.Tensor(value.numpy()))

ms.load_param_into_net(model, ms_params)
""")
    print()


def demo_aipp_preprocessing():
    print("=" * 60)
    print("5. AIPP 离线预处理")
    print("=" * 60)

    print("AIPP (AI Pre-Processing): 在昇腾设备上做预处理")
    print("将预处理融合到模型中, 减少数据搬运")
    print()

    print("--- AIPP 配置文件 ---")
    print("""
aipp_op {
    aipp_mode: static
    input_format: YUV_SP_420

    # 颜色空间转换
    csc_switch: true
    rbuv_swap_switch: false

    # 归一化
    mean_chn_0: 123.675
    mean_chn_1: 116.28
    mean_chn_2: 103.53
    min_chn_0: 58.395
    min_chn_1: 57.12
    min_chn_2: 57.375

    # Resize
    resize_type: 1
    src_image_size_w: 1920
    src_image_size_h: 1080
}
""")

    print("AIPP 优势:")
    print("  1. 预处理在 NPU 上执行, 减少 CPU→NPU 数据搬运")
    print("  2. 支持 YUV/RGB 转换, Resize, Crop, 归一化")
    print("  3. 与模型编译融合, 无额外开销")
    print()


def demo_deployment_comparison():
    print("=" * 60)
    print("6. 不同部署平台对比")
    print("=" * 60)

    print(f"  {'特性':>20} | {'NVIDIA':>15} | {'Ascend':>15} | {'CPU':>10}")
    print(f"  {'':>20} | {'':>15} | {'':>15} | {'':>10}")

    comparisons = [
        ("训练框架", "PyTorch/CUDA", "MindSpore/torch_npu", "PyTorch"),
        ("推理引擎", "TensorRT", "ACL/ATC", "ONNX RT"),
        ("模型格式", ".engine/.plan", ".om", ".onnx"),
        ("通信后端", "NCCL", "HCCL", "Gloo"),
        ("混合精度", "FP16/BF16", "FP16", "FP32"),
        ("量化", "INT8 (Calib)", "INT8 (Calib)", "INT8"),
        ("生态成熟度", "★★★★★", "★★★☆☆", "★★★★☆"),
        ("国产化", "否", "是", "是"),
    ]

    for feature, nvidia, ascend, cpu in comparisons:
        print(f"  {feature:>20} | {nvidia:>15} | {ascend:>15} | {cpu:>10}")

    print()
    print("选择建议:")
    print("  - 通用场景: NVIDIA + TensorRT (生态最成熟)")
    print("  - 国产化要求: Ascend + CANN (合规)")
    print("  - 边缘/低成本: CPU + ONNX Runtime (最灵活)")
    print()


if __name__ == "__main__":
    demo_ascend_concepts()
    demo_cann_workflow()
    demo_torch_npu()
    demo_mindspore_conversion()
    demo_aipp_preprocessing()
    demo_deployment_comparison()
