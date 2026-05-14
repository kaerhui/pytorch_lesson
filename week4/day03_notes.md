# Day 3：昇腾适配探索

---

## 一、昇腾生态概述

### 1.1 华为昇腾计算体系

```
昇腾计算体系
├── 硬件
│   ├── Ascend 910 (训练, 256 TFLOPS FP16)
│   ├── Ascend 310 (推理, 16 TFLOPS FP16)
│   └── Atlas 训练服务器/推理卡
├── 软件
│   ├── CANN (Compute Architecture for Neural Networks)
│   │   ├── ACL (Ascend Computing Language)
│   │   ├── ATC (Ascend Tensor Compiler)
│   │   ├── AOE (Ascend Optimization Engine)
│   │   └── MindStudio (IDE)
│   ├── MindSpore (华为深度学习框架)
│   └── MindX SDK (行业应用开发包)
```

### 1.2 CANN 层级

| 层级 | 组件 | 功能 |
|------|------|------|
| 应用层 | MindX SDK | 行业应用开发 |
| 框架层 | MindSpore / PyTorch / TensorFlow | 训练框架 |
| 加速库 | ACL | 底层计算接口 |
| 编译层 | ATC | 模型编译优化 |
| 驱动层 | Driver/Firmware | 硬件驱动 |

---

## 二、PyTorch → 昇腾适配

### 2.1 torch_npu 简介

```bash
# 安装 torch_npu (昇腾 PyTorch 插件)
pip install torch_npu

# 验证
import torch
import torch_npu
print(torch.npu.is_available())  # True
print(torch.npu.device_count())  # NPU 数量
```

### 2.2 基本使用

```python
import torch
import torch_npu

# 设备选择
device = torch.device('npu:0')

# Tensor 操作
x = torch.randn(3, 3).npu()       # 移到 NPU
y = torch.randn(3, 3, device='npu:0')  # 直接创建在 NPU

# 模型迁移
model = MyModel().to(device)

# 训练循环 (与 CUDA 代码几乎一致)
for data, target in train_loader:
    data, target = data.to(device), target.to(device)
    output = model(data)
    loss = criterion(output, target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### 2.3 CUDA → NPU 代码迁移

```python
# 常见替换:
# torch.cuda → torch.npu
# .cuda() → .npu()
# 'cuda:0' → 'npu:0'
# CUDA_VISIBLE_DEVICES → ASCEND_RT_VISIBLE_DEVICES

# 自动替换脚本
import re

def migrate_cuda_to_npu(source_code):
    replacements = {
        'torch.cuda': 'torch.npu',
        '.cuda()': '.npu()',
        "'cuda'": "'npu'",
        '"cuda"': '"npu"',
        'CUDA_VISIBLE_DEVICES': 'ASCEND_RT_VISIBLE_DEVICES',
        'torch.backends.cudnn': 'torch.backends.cudnn',
    }
    for old, new in replacements.items():
        source_code = source_code.replace(old, new)
    return source_code
```

---

## 三、ATC 模型转换

### 3.1 ONNX → OM

```bash
# ATC 命令行工具
atc \
    --model=model.onnx \
    --output=model \
    --framework=5 \           # 5=ONNX
    --soc_version=Ascend310 \ # 芯片版本
    --input_shape="input:1,3,224,224" \
    --output_type=FP16 \      # 输出精度
    --log=info
```

### 3.2 ATC 常用参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `--model` | 输入模型路径 | `model.onnx` |
| `--framework` | 框架类型 | 5=ONNX, 0=Caffe, 3=MindSpore |
| `--soc_version` | 芯片版本 | Ascend310, Ascend910A |
| `--input_shape` | 输入形状 | `"input:1,3,224,224"` |
| `--dynamic_batch_size` | 动态 batch | `"1,4,8,16"` |
| `--output_type` | 输出精度 | FP16, FP32 |
| `--insert_op_conf` | 插入算子配置 | AIPP 配置文件 |
| `--op_precision_mode` | 算子精度模式 | FP16, AllowFP32ToFP16 |

### 3.3 AIPP (AI Pre-Processing)

```json
// aipp.cfg - 在模型中嵌入前处理
{
    "aipp_op": {
        "aipp_mode": "static",
        "input_format": "YUV420SP_U8",
        "csc_switch": true,
        "rbuv_swap_switch": false,
        "mean_ch_0": 123.675,
        "mean_ch_1": 116.28,
        "mean_ch_2": 103.53,
        "min_ch_0": 0.017,
        "min_ch_1": 0.017,
        "min_ch_2": 0.017,
        "var_reci_ch_0": 4.41,
        "var_reci_ch_1": 4.41,
        "var_reci_ch_2": 4.41,
        "resize": {
            "width": 224,
            "height": 224
        }
    }
}
```

---

## 四、ACL 推理

### 4.1 ACL 推理流程

```python
import acl

# ACL 推理 5 步:
# 1. 初始化 ACL
acl.init()

# 2. 加载模型
model_id = acl.mdl.load_from_file('model.om')

# 3. 创建输入/输出 Dataset
model_desc = acl.mdl.create_desc()
acl.mdl.get_desc(model_desc, model_id)

input_dataset = acl.mdl.create_dataset()
output_dataset = acl.mdl.create_dataset()

# 4. 执行推理
acl.mdl.execute(model_id, input_dataset, output_dataset)

# 5. 获取输出
output = acl.mdl.get_dataset_buffer(output_dataset, 0)
```

### 4.2 Python ACL 封装

```python
class AscendInference:
    def __init__(self, model_path, device_id=0):
        self.device_id = device_id
        acl.init()
        acl.rt.set_device(device_id)

        self.model_id = acl.mdl.load_from_file(model_path)
        self.model_desc = acl.mdl.create_desc()
        acl.mdl.get_desc(self.model_desc, self.model_id)

        self._init_io()

    def _init_io(self):
        self.input_size = acl.mdl.get_num_inputs(self.model_desc)
        self.output_size = acl.mdl.get_num_outputs(self.model_desc)

    def infer(self, input_data):
        input_dataset = acl.mdl.create_dataset()
        for i in range(self.input_size):
            size = acl.mdl.get_input_size_by_index(self.model_desc, i)
            buf = acl.util.bytes_to_ptr(input_data.tobytes())
            dataset_buf = acl.create_data_buffer(buf, size)
            acl.mdl.add_dataset_buffer(input_dataset, dataset_buf)

        output_dataset = acl.mdl.create_dataset()
        for i in range(self.output_size):
            size = acl.mdl.get_output_size_by_index(self.model_desc, i)
            buf, dev_ptr = acl.util.mem_host_to_device(size)
            dataset_buf = acl.create_data_buffer(dev_ptr, size)
            acl.mdl.add_dataset_buffer(output_dataset, dataset_buf)

        acl.mdl.execute(self.model_id, input_dataset, output_dataset)
        return output_dataset

    def __del__(self):
        acl.mdl.unload(self.model_id)
        acl.rt.reset_device(self.device_id)
        acl.finalize()
```

---

## 五、常见适配问题

### 5.1 不支持的算子

```
问题: 某些 PyTorch 算子在昇腾上没有对应实现
解决:
1. 查询支持算子列表: /usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/
2. 用支持的算子替代
3. 自定义算子开发 (TBE)
```

### 5.2 精度对齐

```python
# 精度对齐步骤:
# 1. 逐层对比 CPU 和 NPU 输出
# 2. 定位精度差异大的层
# 3. 检查数据类型 (FP16 vs FP32)
# 4. 检查算子实现差异

def compare_layer_output(model_cpu, model_npu, input_data):
    hooks_cpu = {}
    hooks_npu = {}

    def make_hook(name, storage):
        def hook(module, input, output):
            storage[name] = output.detach().cpu()
        return hook

    for name, module in model_cpu.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            module.register_forward_hook(make_hook(name, hooks_cpu))

    for name, module in model_npu.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            module.register_forward_hook(make_hook(name, hooks_npu))

    model_cpu(input_data.cpu())
    model_npu(input_data.npu())

    for name in hooks_cpu:
        if name in hooks_npu:
            diff = (hooks_cpu[name] - hooks_npu[name]).abs().max().item()
            print(f'{name}: max_diff={diff:.6f}')
```

---

## 本日关键词

`昇腾`, `Ascend`, `CANN`, `ACL`, `ATC`, `torch_npu`, `OM模型`, `AIPP`, `NPU`, `Ascend310`, `Ascend910`, `算子适配`, `精度对齐`, `TBE自定义算子`, `soc_version`, `dynamic_batch_size`
