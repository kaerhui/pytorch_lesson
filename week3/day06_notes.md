# Day 6：TorchScript 与 ONNX 导出

---

## 一、TorchScript

### 1.1 为什么需要 TorchScript

```
PyTorch 动态图的问题:
1. 依赖 Python 解释器 → 部署环境需要 Python
2. 无法做图优化 → 性能有提升空间
3. 无法脱离 Python 运行 → C++ 部署困难

TorchScript 解决方案:
1. 将 PyTorch 模型转为静态图表示
2. 可以在 C++ 中加载和运行 (libtorch)
3. 支持图优化 (算子融合、常量折叠等)
```

### 1.2 两种转换方式

| 方式 | 原理 | 优点 | 缺点 |
|------|------|------|------|
| `torch.jit.trace` | 记录实际运算 | 简单，兼容性好 | 不支持控制流 |
| `torch.jit.script` | 分析 Python 代码 | 支持控制流 | 部分语法不支持 |

### 1.3 torch.jit.trace

```python
import torch

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 5)

    def forward(self, x):
        return self.linear(x)

model = SimpleModel().eval()
example_input = torch.randn(1, 10)

# Tracing: 记录 example_input 经过模型时的所有运算
scripted = torch.jit.trace(model, example_input)

# 保存
scripted.save('model.pt')

# 加载
loaded = torch.jit.load('model.pt')
output = loaded(example_input)
```

### 1.4 trace 的局限性

```python
class ConditionalModel(nn.Module):
    def forward(self, x, flag):
        if flag:          # ❌ trace 只记录实际执行的分支
            return x * 2
        else:
            return x * 3

model = ConditionalModel()
# trace 时 flag=True → 只记录 x*2 的路径
# 运行时 flag=False 仍然执行 x*2!

# 解决: 使用 script
```

### 1.5 torch.jit.script

```python
class ConditionalModel(nn.Module):
    def forward(self, x, flag: bool):
        if flag:          # ✅ script 分析代码，保留所有分支
            return x * 2
        else:
            return x * 3

model = ConditionalModel()
scripted = torch.jit.script(model)

# script 支持的特性:
# - if/else
# - for/while 循环
# - Tensor 操作
# - 部分 Python 标准库

# script 不支持的特性:
# - 动态类型
# - 某些 Python 高级语法
# - 第三方库调用
```

### 1.6 混合使用 trace 和 script

```python
class ComplexModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(10, 20), nn.ReLU())

    def forward(self, x, flag: bool):
        features = self.backbone(x)  # 无控制流 → trace
        if flag:                       # 有控制流 → script
            return features * 2
        return features

# 方式1: 整体 script (推荐)
scripted = torch.jit.script(ComplexModel())

# 方式2: 混合 (对子模块 trace)
class ComplexModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(10, 20), nn.ReLU())

    def forward(self, x, flag: bool):
        features = self.backbone(x)
        if flag:
            return features * 2
        return features

    @torch.jit.export
    def get_features(self, x):
        return self.backbone(x)
```

---

## 二、ONNX 导出

### 2.1 ONNX 简介

ONNX (Open Neural Network Exchange) 是开放的模型交换格式：
- 统一的算子定义
- 跨框架兼容 (PyTorch → ONNX → TensorFlow)
- 多种推理引擎支持 (ONNX Runtime, TensorRT, OpenVINO)

### 2.2 基本导出

```python
import torch

model = MyModel().eval()
example_input = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,                          # 模型
    example_input,                  # 示例输入
    'model.onnx',                   # 输出路径
    opset_version=14,               # ONNX 算子集版本
    input_names=['input'],          # 输入名
    output_names=['output'],        # 输出名
)
```

### 2.3 dynamic_axes (动态维度)

```python
# 默认: 输入形状固定为 (1, 3, 224, 224)
# dynamic_axes: 允许某些维度动态变化

torch.onnx.export(
    model,
    example_input,
    'model.onnx',
    opset_version=14,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={
        'input': {0: 'batch_size'},    # 第0维 (batch) 动态
        'output': {0: 'batch_size'},
    },
)

# 更灵活: 多个维度动态
dynamic_axes={
    'input': {0: 'batch', 2: 'height', 3: 'width'},
    'output': {0: 'batch'},
}
```

### 2.4 opset_version 选择

| 版本 | 新增算子 | 推荐 |
|------|----------|------|
| 9 | BatchNorm, Dropout | 最低兼容 |
| 11 | Clip, Gather, Scatter | 常用 |
| 13 | Conv, MatMul 改进 | 推荐 |
| 14 | Reshape 改进 | 推荐 |
| 15 | EyeLike, ScatterElements | 最新特性 |
| 17 | 增强控制流 | 最新 |

### 2.5 导出验证

```python
# 验证 ONNX 模型
import onnx

model = onnx.load('model.onnx')
onnx.checker.check_model(model)
print("ONNX model is valid!")

# 验证输出一致性
import onnxruntime as ort
import numpy as np

ort_session = ort.InferenceSession('model.onnx')
ort_output = ort_session.run(None, {'input': example_input.numpy()})

with torch.no_grad():
    pt_output = model(example_input).numpy()

np.testing.assert_allclose(pt_output, ort_output[0], rtol=1e-3, atol=1e-5)
print("Outputs match!")
```

---

## 三、常见导出问题与解决

### 3.1 不支持的算子

```python
# 问题: 某些 PyTorch 操作没有对应的 ONNX 算子
# 解决1: 注册自定义算子
class MyOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x * 2

    @staticmethod
    def symbolic(g, x):
        return g.op('MyDomain::MyOp', x)

# 解决2: 用支持的算子替代
# 例如: torch.where → torch.masked_scatter
```

### 3.2 动态形状问题

```python
# 问题: reshape/view 使用了运行时计算的形状
# 解决: 使用动态 axes 或避免动态形状

# ❌ 可能出问题
def forward(self, x):
    B, C, H, W = x.shape
    x = x.reshape(B, -1)  # -1 在 ONNX 中可能有问题

# ✅ 更安全
def forward(self, x):
    x = x.flatten(1)  # flatten 更安全
```

### 3.3 自定义层导出

```python
# 方式1: 分解为基本算子
class CustomLayer(nn.Module):
    def forward(self, x):
        # 用基本算子实现自定义逻辑
        return x * 2 + 1  # 会被导出为 Mul + Add

# 方式2: 注册 ONNX symbolic
class CustomReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.clamp(min=0)

    @staticmethod
    def symbolic(g, x):
        return g.op('Relu', x)  # 映射到 ONNX Relu 算子
```

---

## 四、TensorRT 对接

### 4.1 转换流程

```
PyTorch → ONNX → TensorRT Engine

步骤:
1. torch.onnx.export() 导出 ONNX
2. trtexec 转换:
   trtexec --onnx=model.onnx --saveEngine=model.engine --fp16
3. TensorRT 推理:
   - 层融合 (Conv+BN+ReLU → 单层)
   - 精度校准 (FP16/INT8)
   - Kernel 自动调优
```

### 4.2 torch2trt (Python 接口)

```python
from torch2trt import torch2trt

model = MyModel().eval().cuda()
example_input = torch.randn(1, 3, 224, 224).cuda()

# 转换
model_trt = torch2trt(model, [example_input], fp16_mode=True)

# 推理
output = model_trt(example_input)

# 保存
torch.save(model_trt.state_dict(), 'model_trt.pth')
```

---

## 五、源码阅读指引

### torch/jit/

| 文件 | 关注点 |
|------|--------|
| `trace.py` | `trace` 函数实现 |
| `script.py` | `script` 函数实现 |
| `_script.py` | ScriptModule 的生成 |

### torch/onnx/

| 文件 | 关注点 |
|------|--------|
| `utils.py` | `export` 函数实现 |
| `symbolic_opset*.py` | 各版本算子映射 |

---

## 本日关键词

`TorchScript`, `torch.jit.trace`, `torch.jit.script`, `libtorch`, `ONNX`, `opset_version`, `dynamic_axes`, `input_names`, `output_names`, `symbolic`, `自定义算子`, `TensorRT`, `trtexec`, `torch2trt`, `层融合`, `FP16推理`, `ONNX验证`
