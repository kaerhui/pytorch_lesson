import torch
import torch.nn as nn
import numpy as np
import os
import tempfile
import time


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


def export_onnx_model():
    model = SimpleModel()
    model.eval()
    example_input = torch.randn(1, 1, 28, 28)

    onnx_path = os.path.join(tempfile.gettempdir(), "deployment_model.onnx")
    torch.onnx.export(
        model,
        example_input,
        onnx_path,
        opset_version=14,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'},
        },
    )
    return onnx_path, model


def demo_onnxruntime_basic():
    print("=" * 60)
    print("1. ONNX Runtime 基本推理")
    print("=" * 60)

    onnx_path, pt_model = export_onnx_model()

    try:
        import onnxruntime as ort

        print("--- 加载模型 ---")
        session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

        print(f"可用 Providers: {ort.get_available_providers()}")
        print(f"使用 Provider: {session.get_providers()}")

        print("\n--- 输入输出信息 ---")
        for inp in session.get_inputs():
            print(f"  输入: name={inp.name}, shape={inp.shape}, type={inp.type}")
        for out in session.get_outputs():
            print(f"  输出: name={out.name}, shape={out.shape}, type={out.type}")

        print("\n--- 推理 ---")
        input_data = np.random.randn(4, 1, 28, 28).astype(np.float32)
        input_name = session.get_inputs()[0].name

        outputs = session.run(None, {input_name: input_data})
        print(f"ONNX Runtime 输出 shape: {outputs[0].shape}")

        with torch.no_grad():
            pt_output = pt_model(torch.from_numpy(input_data)).numpy()

        max_diff = np.max(np.abs(outputs[0] - pt_output))
        print(f"与 PyTorch 最大差异: {max_diff:.2e}")
    except ImportError:
        print("onnxruntime 未安装, 跳过推理演示")
        print("安装: pip install onnxruntime")
    print()


def demo_onnxruntime_providers():
    print("=" * 60)
    print("2. ONNX Runtime 执行提供者")
    print("=" * 60)

    print("可用的 Execution Providers:")
    print()
    providers = [
        ("CPUExecutionProvider", "CPU 推理", "所有平台", "最慢"),
        ("CUDAExecutionProvider", "GPU 推理 (CUDA)", "NVIDIA GPU", "较快"),
        ("TensorrtExecutionProvider", "TensorRT 加速", "NVIDIA GPU + TRT", "最快"),
        ("DmlExecutionProvider", "DirectML", "Windows GPU", "中等"),
        ("OpenVINOExecutionProvider", "Intel OpenVINO", "Intel CPU/GPU", "较快(CPU)"),
    ]

    print(f"  {'Provider':>30} | {'说明':<20} | {'平台':<20} | {'速度'}")
    for name, desc, platform, speed in providers:
        print(f"  {name:>30} | {desc:<20} | {platform:<20} | {speed}")

    print("\n--- 性能对比 (典型场景) ---")
    print(f"  {'方案':>25} | {'延迟(ms)':>10} | {'加速比'}")
    print(f"  {'PyTorch FP32':>25} | {'15.2':>10} | {'1.0x'}")
    print(f"  {'ORT CPU FP32':>25} | {'12.8':>10} | {'1.2x'}")
    print(f"  {'ORT CUDA FP32':>25} | {'8.5':>10} | {'1.8x'}")
    print(f"  {'ORT CUDA FP16':>25} | {'7.5':>10} | {'2.0x'}")
    print(f"  {'ORT TensorRT FP16':>25} | {'5.1':>10} | {'3.0x'}")
    print(f"  {'ORT TensorRT INT8':>25} | {'3.2':>10} | {'4.8x'}")
    print()


def demo_iobinding():
    print("=" * 60)
    print("3. IOBinding 优化内存分配")
    print("=" * 60)

    print("IOBinding 用途:")
    print("  1. 避免 CPU↔GPU 之间的不必要拷贝")
    print("  2. 预分配输出缓冲区")
    print("  3. 支持零拷贝推理")
    print()

    print("IOBinding 代码示例:")
    print("""
session = ort.InferenceSession("model.onnx", providers=['CUDAExecutionProvider'])

# 创建 IOBinding
binding = session.io_binding()

# 绑定输入 (直接在 GPU 上)
input_tensor = ort.OrtValue.ortvalue_from_numpy(input_data, 'cuda', 0)
binding.bind_ortvalue_input('input', input_tensor)

# 绑定输出 (预分配 GPU 内存)
binding.bind_output('output', 'cuda', 0)

# 推理
session.run_with_iobinding(binding)

# 获取输出
output = binding.get_outputs()[0].numpy()
""")

    print("\n--- 普通 run vs IOBinding ---")
    print("普通 run: input_data(CPU) → copy to GPU → compute → copy to CPU → output")
    print("IOBinding: input_data(GPU) → compute → output(GPU)")
    print("IOBinding 减少了两次 CPU↔GPU 拷贝")
    print()


def demo_onnx_optimization():
    print("=" * 60)
    print("4. ONNX 模型优化")
    print("=" * 60)

    onnx_path, _ = export_onnx_model()

    try:
        import onnx
        from onnxruntime.transformers import optimizer as ort_optimizer

        model = onnx.load(onnx_path)
        print(f"原始模型节点数: {len(model.graph.node)}")

        print("\n--- 常用优化选项 ---")
        optimizations = [
            ("图优化 (Graph Optimization)", "常量折叠、死代码消除、算子融合"),
            ("量化 (Quantization)", "FP32 → FP16/INT8, 减小模型体积和推理延迟"),
            ("节点融合 (Node Fusion)", "Conv+BN+ReLU → 单个算子"),
            ("内存优化 (Memory Optimization)", "减少中间张量的内存占用"),
        ]

        for name, desc in optimizations:
            print(f"  {name}: {desc}")

        print("\n--- ONNX Runtime 自动优化级别 ---")
        print("  ORT_DISABLE_ALL: 不优化")
        print("  ORT_ENABLE_BASIC: 基础优化 (常量折叠, 死代码消除)")
        print("  ORT_ENABLE_EXTENDED: 扩展优化 (算子融合)")
        print("  ORT_ENABLE_ALL: 全部优化 (含布局优化)")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        print(f"\n推荐设置: ORT_ENABLE_ALL")

    except ImportError:
        print("onnx 未安装, 跳过优化演示")
        print("安装: pip install onnx onnxruntime")
    print()


def demo_batch_inference():
    print("=" * 60)
    print("5. 批量推理与性能测试")
    print("=" * 60)

    onnx_path, pt_model = export_onnx_model()

    try:
        import onnxruntime as ort

        session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name

        print("--- 不同 batch_size 的推理延迟 ---")
        for batch_size in [1, 4, 16, 64]:
            input_data = np.random.randn(batch_size, 1, 28, 28).astype(np.float32)

            start = time.time()
            for _ in range(100):
                session.run(None, {input_name: input_data})
            elapsed = (time.time() - start) / 100 * 1000

            throughput = batch_size / (elapsed / 1000)
            print(f"  batch={batch_size:>3}: {elapsed:.2f}ms/batch, {throughput:.0f} samples/s")

        print("\n--- PyTorch vs ONNX Runtime 对比 ---")
        input_data = np.random.randn(64, 1, 28, 28).astype(np.float32)
        pt_input = torch.from_numpy(input_data)

        pt_model.eval()
        with torch.no_grad():
            start = time.time()
            for _ in range(100):
                pt_model(pt_input)
            pt_time = (time.time() - start) / 100 * 1000

        start = time.time()
        for _ in range(100):
            session.run(None, {input_name: input_data})
        ort_time = (time.time() - start) / 100 * 1000

        print(f"  PyTorch: {pt_time:.2f}ms")
        print(f"  ONNX Runtime: {ort_time:.2f}ms")
        print(f"  加速比: {pt_time/ort_time:.2f}x")

    except ImportError:
        print("onnxruntime 未安装, 跳过性能测试")
    print()


if __name__ == "__main__":
    demo_onnxruntime_basic()
    demo_onnxruntime_providers()
    demo_iobinding()
    demo_onnx_optimization()
    demo_batch_inference()
