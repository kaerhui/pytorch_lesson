# Day 1：ONNX Runtime 部署

---

## 一、ONNX Runtime 概述

### 1.1 什么是 ONNX Runtime

ONNX Runtime (ORT) 是微软开源的高性能推理引擎：
- 支持 ONNX 格式模型
- 跨平台 (Windows/Linux/macOS/ARM)
- 多种执行提供者 (Execution Provider)
- 比 PyTorch 原生推理快 1.5-5x

### 1.2 安装

```bash
# CPU 版本
pip install onnxruntime

# GPU 版本 (CUDA)
pip install onnxruntime-gpu

# 验证
python -c "import onnxruntime; print(onnxruntime.get_available_providers())"
# ['CPUExecutionProvider', 'CUDAExecutionProvider']
```

---

## 二、基本推理流程

### 2.1 InferenceSession

```python
import onnxruntime as ort
import numpy as np

# 创建推理会话
session = ort.InferenceSession(
    'model.onnx',
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider'],
)

# 查看输入/输出信息
for inp in session.get_inputs():
    print(f'Input: name={inp.name}, shape={inp.shape}, type={inp.type}')

for out in session.get_outputs():
    print(f'Output: name={out.name}, shape={out.shape}, type={out.type}')

# 推理
input_name = session.get_inputs()[0].name
output = session.run(None, {input_name: np_input})

# session.run 参数:
# output_names: None (返回所有输出) 或指定输出名列表
# input_feed: {输入名: numpy数组} 字典
```

### 2.2 SessionOptions

```python
opts = ort.SessionOptions()

# 图优化级别
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
# ORT_DISABLE_ALL: 不优化
# ORT_ENABLE_BASIC: 基本优化 (常量折叠等)
# ORT_ENABLE_EXTENDED: 扩展优化 (算子融合等)
# ORT_ENABLE_ALL: 全部优化 (包含布局转换)

# 线程数
opts.intra_op_num_threads = 4   # 算子内并行线程数
opts.inter_op_num_threads = 2   # 算子间并行线程数

# 并行执行
opts.execution_mode = ort.ExecutionMode.ORT_PARALLEL

# 内存优化
opts.enable_mem_pattern = True   # 内存模式优化
opts.enable_mem_reuse = True     # 内存复用

session = ort.InferenceSession('model.onnx', opts, providers=['CPUExecutionProvider'])
```

---

## 三、IOBinding (高级用法)

### 3.1 为什么需要 IOBinding

```
普通 session.run():
  1. 将输入从 GPU → CPU (numpy)
  2. ORT 将输入从 CPU → GPU
  3. 推理
  4. ORT 将输出从 GPU → CPU
  5. 返回 numpy 数组

IOBinding:
  1. 直接在 GPU 上绑定输入/输出
  2. 推理
  3. 输出已在 GPU 上

优势: 避免 GPU ↔ CPU 数据拷贝
```

### 3.2 IOBinding 使用

```python
import torch
import onnxruntime as ort

session = ort.InferenceSession('model.onnx', providers=['CUDAExecutionProvider'])

# 创建 IOBinding
binding = session.io_binding()

# 绑定输入 (PyTorch GPU Tensor → ORT)
input_tensor = torch.randn(1, 3, 224, 224).cuda()
binding.bind_input(
    name='input',
    device_type='cuda',
    device_id=0,
    element_type=np.float32,
    shape=input_tensor.shape,
    buffer_ptr=input_tensor.data_ptr(),
)

# 绑定输出
binding.bind_output('output', device_type='cuda', device_id=0)

# 推理
session.run_with_iobinding(binding)

# 获取输出
output = binding.get_outputs()[0]  # numpy array on GPU
output_tensor = torch.from_numpy(output).cuda()
```

---

## 四、Execution Provider

### 4.1 常用 EP

| EP | 平台 | 加速硬件 |
|----|------|----------|
| CPUExecutionProvider | 全平台 | CPU |
| CUDAExecutionProvider | Linux/Windows | NVIDIA GPU |
| TensorrtExecutionProvider | Linux | NVIDIA GPU (TensorRT) |
| OpenVINOExecutionProvider | Linux/Windows | Intel CPU/GPU/VPU |
| DmlExecutionProvider | Windows | DirectML (GPU) |
| NNAPIExecutionProvider | Android | NPU |
| CoreMLExecutionProvider | macOS/iOS | Apple Neural Engine |

### 4.2 CUDA EP 配置

```python
providers = [
    ('CUDAExecutionProvider', {
        'device_id': 0,
        'arena_extend_strategy': 'kNextPowerOfTwo',
        'gpu_mem_limit': 2 * 1024 * 1024 * 1024,  # 2GB
        'cudnn_conv_algo_search': 'EXHAUSTIVE',     # 搜索最优卷积算法
        'do_copy_in_default_stream': True,
    }),
    'CPUExecutionProvider',  # fallback
]

session = ort.InferenceSession('model.onnx', providers=providers)
```

### 4.3 TensorRT EP

```python
providers = [
    ('TensorrtExecutionProvider', {
        'trt_max_workspace_size': 1 << 30,  # 1GB
        'trt_fp16_enable': True,             # FP16 推理
        'trt_cache_path': './trt_cache',     # 缓存路径
    }),
]

session = ort.InferenceSession('model.onnx', providers=providers)
# 首次运行: ONNX → TensorRT engine (较慢)
# 后续运行: 直接加载缓存的 engine (快速)
```

---

## 五、模型优化与量化

### 5.1 ONNX 模型优化

```python
from onnxruntime.transformers import optimizer

# 优化模型
optimized_model = optimizer.optimize_model(
    'model.onnx',
    model_type='bert',       # 模型类型
    num_heads=12,            # 注意力头数
    hidden_size=768,         # 隐藏层大小
)

optimized_model.save_model_to_file('model_optimized.onnx')
```

### 5.2 ONNX 动态量化

```python
from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic(
    model_input='model.onnx',
    model_output='model_quant.onnx',
    weight_type=QuantType.QUInt8,  # 权重量化类型
    per_channel=True,               # per-channel 量化
    reduce_range=True,              # 减少量化范围 (提升精度)
)
```

### 5.3 ONNX 静态量化

```python
from onnxruntime.quantization import quantize_static, CalibrationDataReader

class MyCalibrationReader(CalibrationDataReader):
    def __init__(self, calibration_data):
        self.data = calibration_data
        self.index = 0

    def get_next(self):
        if self.index >= len(self.data):
            return None
        input_data = self.data[self.index]
        self.index += 1
        return {'input': input_data}

quantize_static(
    model_input='model.onnx',
    model_output='model_quant_static.onnx',
    calibration_data_reader=MyCalibrationReader(calib_data),
    quant_format=QuantFormat.QDQ,  # QDQ 格式
    weight_type=QuantType.QInt8,
    per_channel=True,
)
```

---

## 六、性能调优

### 6.1 性能分析

```python
# 开启 profiling
opts = ort.SessionOptions()
opts.enable_profiling = True
session = ort.InferenceSession('model.onnx', opts)

output = session.run(None, {'input': np_input})

# 查看 profiling 结果
profile_file = session.end_profiling()
print(f'Profile saved to: {profile_file}')
```

### 6.2 常见优化技巧

| 技巧 | 说明 | 效果 |
|------|------|------|
| 固定输入形状 | 避免动态形状 | 10-30% 提升 |
| FP16 推理 | 使用 TensorRT EP | 2-3x 加速 |
| INT8 量化 | 静态量化 + 校准 | 3-4x 加速 |
| IOBinding | 避免 CPU-GPU 拷贝 | 减少 10-20% 延迟 |
| 线程调优 | 调整 intra/inter 线程数 | CPU 推理 10-30% 提升 |

---

## 本日关键词

`ONNX Runtime`, `InferenceSession`, `SessionOptions`, `IOBinding`, `ExecutionProvider`, `CUDAExecutionProvider`, `TensorrtExecutionProvider`, `OpenVINO`, `动态量化`, `静态量化`, `CalibrationDataReader`, `graph_optimization_level`, `profiling`, `QDQ格式`, `per_channel量化`
