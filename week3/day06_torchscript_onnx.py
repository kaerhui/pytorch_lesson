import torch
import torch.nn as nn
import os
import tempfile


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


def demo_torchscript_trace():
    print("=" * 60)
    print("1. TorchScript — torch.jit.trace")
    print("=" * 60)

    model = SimpleModel()
    model.eval()
    example_input = torch.randn(1, 1, 28, 28)

    traced_model = torch.jit.trace(model, example_input)

    print(f"原始模型类型: {type(model)}")
    print(f"Traced 模型类型: {type(traced_model)}")

    test_input = torch.randn(4, 1, 28, 28)
    with torch.no_grad():
        orig_out = model(test_input)
        traced_out = traced_model(test_input)

    print(f"输出一致: {torch.allclose(orig_out, traced_out, atol=1e-6)}")

    print("\n--- trace 的局限性 ---")
    print("只记录实际执行的路径, 不记录控制流:")
    print("  if x.sum() > 0: ... else: ...")
    print("  trace 只记录输入走过的那个分支")

    save_path = os.path.join(tempfile.gettempdir(), "traced_model.pt")
    traced_model.save(save_path)
    loaded = torch.jit.load(save_path)
    loaded_out = loaded(test_input)
    print(f"\n保存/加载后输出一致: {torch.allclose(orig_out, loaded_out, atol=1e-6)}")
    print()


def demo_torchscript_script():
    print("=" * 60)
    print("2. TorchScript — torch.jit.script")
    print("=" * 60)

    class ModelWithControlFlow(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 10)

        def forward(self, x):
            if x.sum() > 0:
                return self.fc(x) * 2
            else:
                return self.fc(x) * 0.5

    model = ModelWithControlFlow()
    model.eval()

    try:
        scripted = torch.jit.script(model)
        print(f"Scripted 模型类型: {type(scripted)}")

        x_pos = torch.randn(2, 10) + 5
        x_neg = torch.randn(2, 10) - 5

        with torch.no_grad():
            out_pos = scripted(x_pos)
            out_neg = scripted(x_neg)

        print(f"正输入走 if 分支: output mean={out_pos.mean():.4f}")
        print(f"负输入走 else 分支: output mean={out_neg.mean():.4f}")
        print("script 正确处理了控制流!")
    except Exception as e:
        print(f"script 失败: {e}")

    print("\n--- trace vs script 对比 ---")
    print(f"{'特性':>20}: {'trace':<25} | {'script':<25}")
    print(f"{'控制流':>20}: {'不支持':<25} | {'支持':<25}")
    print(f"{'使用难度':>20}: {'简单':<25} | {'可能需修改代码':<25}")
    print(f"{'适用场景':>20}: {'固定结构模型':<25} | {'有控制流的模型':<25}")
    print(f"{'Python特性':>20}: {'不限制':<25} | {'受限子集':<25}")
    print()


def demo_onnx_export():
    print("=" * 60)
    print("3. ONNX 导出")
    print("=" * 60)

    model = SimpleModel()
    model.eval()
    example_input = torch.randn(1, 1, 28, 28)

    onnx_path = os.path.join(tempfile.gettempdir(), "model.onnx")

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

    print(f"ONNX 模型已导出: {onnx_path}")
    print(f"文件大小: {os.path.getsize(onnx_path) / 1024:.2f} KB")

    print("\n--- opset_version 选择 ---")
    print("  opset 11: 基础支持, 兼容性最好")
    print("  opset 13: 支持 ConvTranspose 等新算子")
    print("  opset 14: 支持 HardSwish, HardSigmoid 等")
    print("  opset 17: 最新特性, 部分推理引擎可能不支持")

    print("\n--- dynamic_axes 详解 ---")
    print("  指定哪些维度是动态的")
    print("  {0: 'batch_size'}: 第0维 (batch) 是动态的")
    print("  不指定: 所有维度固定为导出时的形状")

    print("\n--- 常见导出问题 ---")
    print("  1. 自定义算子不支持 → 需注册 ONNX 自定义算子")
    print("  2. 动态形状 → 使用 dynamic_axes")
    print("  3. 控制流 → 需用 script 而非 trace")
    print("  4. in-place 操作 → 可能导致导出失败")
    print()


def demo_onnx_validation():
    print("=" * 60)
    print("4. ONNX 模型验证")
    print("=" * 60)

    model = SimpleModel()
    model.eval()
    example_input = torch.randn(1, 1, 28, 28)

    onnx_path = os.path.join(tempfile.gettempdir(), "model_validate.onnx")
    torch.onnx.export(model, example_input, onnx_path, opset_version=14)

    try:
        import onnx
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX 模型验证通过!")

        print(f"\n模型信息:")
        print(f"  opset_version: {onnx_model.opset_import[0].version}")
        print(f"  输入: {[inp.name for inp in onnx_model.graph.input]}")
        print(f"  输出: {[out.name for out in onnx_model.graph.output]}")

        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(onnx_path)
            input_name = sess.get_inputs()[0].name
            test_input = example_input.numpy()
            ort_output = sess.run(None, {input_name: test_input})[0]

            with torch.no_grad():
                pt_output = model(example_input).numpy()

            import numpy as np
            max_diff = np.max(np.abs(ort_output - pt_output))
            print(f"\nONNX Runtime vs PyTorch 最大差异: {max_diff:.2e}")
        except ImportError:
            print("onnxruntime 未安装, 跳过推理验证")
    except ImportError:
        print("onnx 库未安装, 跳过验证")
        print("安装: pip install onnx onnxruntime")
    print()


def demo_tensorrt_concept():
    print("=" * 60)
    print("5. TensorRT 对接概念")
    print("=" * 60)

    print("PyTorch → TensorRT 部署流程:")
    print()
    print("方式一: ONNX → TensorRT (最常用)")
    print("  1. PyTorch 导出 ONNX")
    print("  2. trtexec --onnx=model.onnx --saveEngine=model.engine")
    print("  3. 用 TensorRT Runtime 加载 .engine 推理")
    print()
    print("方式二: torch2trt (直接转换)")
    print("  from torch2trt import torch2trt")
    print("  model_trt = torch2trt(model, [example_input])")
    print()
    print("方式三: Torch-TensorRT (NVIDIA 官方)")
    print("  import torch_tensorrt")
    print("  model_trt = torch_tensorrt.compile(model, ...)")
    print()

    print("TensorRT 优化技术:")
    print("  1. 层融合 (Layer Fusion): Conv+BN+ReLU → 单个层")
    print("  2. 精度校准 (INT8 Calibration): FP32 → INT8 量化")
    print("  3. Kernel Auto-Tuning: 选择最优 CUDA kernel")
    print("  4. 动态内存: 复用中间张量内存")
    print("  5. 多流执行: 并行执行独立子图")
    print()

    print("典型加速比:")
    print("  FP32 → FP16: 2-4x 加速")
    print("  FP32 → INT8: 4-8x 加速 (需要校准)")
    print("  层融合: 额外 1.2-1.5x 加速")
    print()


def demo_model_size_comparison():
    print("=" * 60)
    print("6. 不同导出格式大小对比")
    print("=" * 60)

    model = SimpleModel()
    model.eval()

    save_dir = tempfile.gettempdir()

    pt_path = os.path.join(save_dir, "model_full.pt")
    torch.save(model, pt_path)

    sd_path = os.path.join(save_dir, "model_state_dict.pt")
    torch.save(model.state_dict(), sd_path)

    scripted = torch.jit.script(model)
    ts_path = os.path.join(save_dir, "model_torchscript.pt")
    scripted.save(ts_path)

    onnx_path = os.path.join(save_dir, "model_compare.onnx")
    example_input = torch.randn(1, 1, 28, 28)
    torch.onnx.export(model, example_input, onnx_path, opset_version=14)

    print(f"{'格式':>20}: {'大小':>12} | {'说明'}")
    print(f"{'torch.save(完整)':>20}: {os.path.getsize(pt_path)/1024:>10.1f}KB | 包含模型结构和参数")
    print(f"{'state_dict':>20}: {os.path.getsize(sd_path)/1024:>10.1f}KB | 仅参数")
    print(f"{'TorchScript':>20}: {os.path.getsize(ts_path)/1024:>10.1f}KB | 可独立运行")
    print(f"{'ONNX':>20}: {os.path.getsize(onnx_path)/1024:>10.1f}KB | 跨框架标准格式")

    for path in [pt_path, sd_path, ts_path, onnx_path]:
        if os.path.exists(path):
            os.remove(path)

    print()


if __name__ == "__main__":
    demo_torchscript_trace()
    demo_torchscript_script()
    demo_onnx_export()
    demo_onnx_validation()
    demo_tensorrt_concept()
    demo_model_size_comparison()
