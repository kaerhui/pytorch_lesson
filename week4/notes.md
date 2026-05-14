# 第4周：部署实战、多模态拓展与面试闭环模拟

## 本周目标
给出完整的边端部署演示，并展示对前沿多模态的探索。

---

## Day 1：ONNX Runtime 部署

### 1.1 ONNX 模型加载与推理

```python
import onnxruntime as ort

# 加载模型
session = ort.InferenceSession("model.onnx")

# 获取输入输出信息
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# 推理
result = session.run([output_name], {input_name: input_data})
```

### 1.2 CPU/CUDA 执行提供者

```python
# CPU 推理
session = ort.InferenceSession("model.onnx", providers=['CPUExecutionProvider'])

# CUDA 推理
session = ort.InferenceSession("model.onnx", providers=['CUDAExecutionProvider'])

# TensorRT 推理
session = ort.InferenceSession("model.onnx", providers=['TensorrtExecutionProvider'])
```

### 1.3 IOBinding

IOBinding 用于优化输入输出内存分配，避免不必要的拷贝：

```python
binding = session.io_binding()
binding.bind_cpu_input('input', input_data)
binding.bind_output('output')
session.run_with_iobinding(binding)
output = binding.get_outputs()[0]
```

### 1.4 自定义算子注册

当 ONNX 模型包含自定义算子时，需要在 ONNX Runtime 中注册：

```python
from onnxruntime_extensions import get_library_path
so = ort.SessionOptions()
so.register_custom_ops_library(get_library_path())
session = ort.InferenceSession("model.onnx", so)
```

---

## Day 2：边端推理实例

### 2.1 完整推理流水线

```
前处理 (预处理) → 模型推理 → 后处理 (解码/过滤)
```

### 2.2 YOLO 检测 → ONNX → ONNX Runtime 推理

```python
# 前处理
def preprocess(image, input_size=(640, 640)):
    image = cv2.resize(image, input_size)
    image = image.astype(np.float32) / 255.0
    image = image.transpose(2, 0, 1)  # HWC → CHW
    image = np.expand_dims(image, 0)  # 添加 batch 维
    return image

# 推理
outputs = session.run(None, {'images': preprocessed})

# 后处理: NMS
def postprocess(outputs, conf_threshold=0.5, iou_threshold=0.4):
    boxes, scores, class_ids = decode_predictions(outputs)
    keep = nms(boxes, scores, iou_threshold)
    return boxes[keep], scores[keep], class_ids[keep]
```

### 2.3 TensorRT 加速对比

| 方案 | 延迟 (ms) | 吞吐 (FPS) | 精度 |
|------|-----------|-----------|------|
| PyTorch FP32 | 15.2 | 65 | FP32 |
| ONNX Runtime FP32 | 12.8 | 78 | FP32 |
| ONNX Runtime FP16 | 7.5 | 133 | FP16 |
| TensorRT FP16 | 5.1 | 196 | FP16 |
| TensorRT INT8 | 3.2 | 312 | INT8 |

---

## Day 3：昇腾适配探索

### 3.1 CANN/ACL 基本概念

- **CANN** (Compute Architecture for Neural Networks)：华为昇腾 AI 计算框架
- **ACL** (Ascend Computing Language)：昇腾计算语言，底层 API
- **ATC** (Ascend Tensor Compiler)：模型编译工具，将 ONNX/CAF 模型转为 .om

### 3.2 昇腾设备上的模型迁移流程

```
PyTorch 模型 → ONNX → ATC 编译 → .om 文件 → ACL 推理
```

### 3.3 torch_npu 包使用

```python
import torch_npu

# 设备管理
device = torch.device("npu:0")
model = model.to(device)
x = x.to(device)

# 与 CUDA 类似的 API
output = model(x)
```

---

## Day 4：多模态大模型应用

### 4.1 加载多模态模型

```python
from transformers import AutoModel, AutoTokenizer

model = AutoModel.from_pretrained("Qwen/Qwen-VL", trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen-VL", trust_remote_code=True)
```

### 4.2 ViT + SFT 架构

- **ViT (Vision Transformer)**：将图像切分为 patch，通过 Transformer 编码
- **Cross-Attention**：文本 query 关注图像特征
- **SFT (Supervised Fine-Tuning)**：在指令数据上微调

### 4.3 图像问答推理流程

```
图像 → ViT Encoder → 图像特征
                         ↓
文本 → Tokenizer → Text Embedding → Cross-Attention → LLM → 回答
```

---

## Day 5：数据闭环全流程

### 5.1 完整数据闭环

```
数据标注 → 数据集划分 → 模型训练 → 模型评估 → 难例挖掘 → 数据回流 → 重新训练
```

### 5.2 难例挖掘策略

- **置信度阈值**：模型低置信度的样本为难例
- **Loss 排序**：Loss 最高的样本为难例
- **主动学习**：选择模型最不确定的样本标注

### 5.3 难例采集的 DataLoader 扩展

```python
class HardSampleDataLoader:
    def __init__(self, loader, confidence_threshold=0.3):
        self.loader = loader
        self.threshold = confidence_threshold
        self.hard_samples = []

    def collect_hard_samples(self, model):
        model.eval()
        with torch.no_grad():
            for data, target in self.loader:
                output = model(data)
                confidence = F.softmax(output, dim=1).max(1)[0]
                hard_mask = confidence < self.threshold
                if hard_mask.any():
                    self.hard_samples.append(data[hard_mask])
```

---

## Day 6：面试技术报告撰写

### 6.1 项目口述框架 (3 分钟)

1. **项目背景** (20s)：解决什么问题
2. **技术方案** (60s)：架构选择、关键技术
3. **难点与解决** (60s)：遇到的坑和解决方案
4. **成果与数据** (20s)：量化结果

### 6.2 核心亮点准备

- **torch.onnx → TensorRT 加速比**：从 X ms → Y ms，N 倍加速
- **DDP 训练细节**：从单卡到 4 卡，线性加速比 3.7x
- **梯度排查案例**：如何定位梯度消失/爆炸

---

## Day 7：全量知识点模拟面试

### 面试高频问题

1. PyTorch 的动态图和静态图有什么区别？
2. DataLoader 的 num_workers 怎么设置？pin_memory 的原理？
3. model.train() 和 model.eval() 的区别？对 BN 和 Dropout 的影响？
4. 为什么要 zero_grad()？梯度累加的原理和应用？
5. CrossEntropyLoss 内部做了什么？为什么数值稳定？
6. nn.Module 的 __setattr__ 做了什么？state_dict 的结构？
7. 如何自定义 autograd.Function？save_for_backward 的必要性？
8. DDP 和 DP 的区别？Ring All-Reduce 的原理？
9. 混合精度训练的原理？GradScaler 的工作流程？
10. 量化的三种方式？QAT 和静态量化的区别？
11. 知识蒸馏的损失函数？温度参数的作用？
12. TorchScript trace 和 script 的区别？
13. ONNX 导出时 dynamic_axes 的作用？
14. 如何排查梯度消失/爆炸？

---

## 第4周关键词速查

`ONNX Runtime`, `IOBinding`, `TensorRT`, `torch2trt`, `CANN`, `ACL`, `MindSpore`, `昇腾`, `Qwen-VL`, `GLM-4.5V`, `transformers`, `ViT`, `cross-attention`, `难例挖掘`, `数据回流`, `A/B测试`, `灰度发布`, `model serving`
