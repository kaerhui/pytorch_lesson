# Day 2：边端推理实例

---

## 一、边端推理概述

### 1.1 边端设备分类

| 设备类型 | 代表 | 算力 | 功耗 |
|----------|------|------|------|
| 嵌入式 GPU | Jetson Nano/Xavier/Orin | 0.5-32 TOPS | 5-30W |
| 移动 SoC | 骁龙 888/8 Gen3 | 10-50 TOPS | 3-8W |
| 专用 NPU | 瑞芯微 RK3588, 全志 V853 | 2-6 TOPS | 2-5W |
| 边缘 TPU | Google Coral | 4 TOPS | 2W |
| FPGA | Xilinx Zynq | 可变 | 5-15W |

### 1.2 边端推理挑战

```
1. 算力有限 → 需要模型压缩 (量化/剪枝)
2. 内存有限 → 需要控制模型大小
3. 功耗限制 → 需要低功耗推理
4. 实时性要求 → 需要低延迟
5. 环境多样 → 需要跨平台部署
```

---

## 二、ONNX → TensorRT 部署

### 2.1 TensorRT 简介

NVIDIA 的高性能推理优化器：
- 层融合 (Conv+BN+ReLU → 单层)
- 精度校准 (FP16/INT8)
- Kernel 自动调优
- 动态显存管理

### 2.2 Python API 转换

```python
import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)

def build_engine(onnx_path, fp16=True, int8=False, max_batch=1):
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    # 解析 ONNX
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            return None

    # 配置
    config = builder.create_builder_config()
    config.max_workspace_size = 1 << 30  # 1GB

    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    if int8:
        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = MyCalibrator()  # INT8 校准器

    # 动态形状
    profile = builder.create_optimization_profile()
    profile.set_shape('input', (1, 3, 224, 224), (8, 3, 224, 224), (16, 3, 224, 224))
    config.add_optimization_profile(profile)

    # 构建 engine
    engine = builder.build_engine(network, config)
    return engine

# 保存 engine
engine = build_engine('model.onnx')
with open('model.engine', 'wb') as f:
    f.write(engine.serialize())
```

### 2.3 TensorRT 推理

```python
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

class TRTInference:
    def __init__(self, engine_path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

    def infer(self, input_data):
        # 分配显存
        input_shape = input_data.shape
        output_shape = self.context.get_binding_shape(1)

        input_mem = cuda.mem_alloc(input_data.nbytes)
        output_mem = cuda.mem_alloc(np.prod(output_shape) * 4)

        bindings = [int(input_mem), int(output_mem)]

        # 拷贝输入到 GPU
        cuda.memcpy_htod(input_mem, input_data)

        # 执行推理
        self.context.execute_v2(bindings)

        # 拷贝输出到 CPU
        output = np.empty(output_shape, dtype=np.float32)
        cuda.memcpy_dtoh(output, output_mem)

        return output
```

---

## 三、移动端部署

### 3.1 NCNN (腾讯)

```bash
# 安装
git clone https://github.com/Tencent/ncnn.git
cd ncnn && mkdir build && cd build
cmake .. && make -j4
```

```python
# PyTorch → ONNX → NCNN
import torch

model = MyModel().eval()
torch.onnx.export(model, example_input, 'model.onnx', opset_version=11)

# 命令行转换
# onnx2ncnn model.onnx model.param model.bin

# 优化
# ncnnoptimize model.param model.bin model_opt.param model_opt.bin 65536
```

### 3.2 MNN (阿里)

```bash
# 安装
git clone https://github.com/alibaba/MNN.git
cd MNN && mkdir build && cd build
cmake .. && make -j4
```

```python
# PyTorch → ONNX → MNN
# MNNConvert -f ONNX --model model.onnx --MNNModel model.mnn --bizCode MNN
```

### 3.3 TFLite (Google)

```python
import tensorflow as tf

# PyTorch → ONNX → TensorFlow → TFLite
# 步骤1: onnx-tf convert -i model.onnx -o model_tf
# 步骤2:
converter = tf.lite.TFLiteConverter.from_saved_model('model_tf')
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open('model.tflite', 'wb') as f:
    f.write(tflite_model)
```

---

## 四、前处理与后处理

### 4.1 前处理流水线

```python
import cv2
import numpy as np

class Preprocessor:
    def __init__(self, input_size=(224, 224), mean=None, std=None):
        self.input_size = input_size
        self.mean = np.array(mean or [0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array(std or [0.229, 0.224, 0.225], dtype=np.float32)

    def __call__(self, image_path):
        # 1. 读取图像
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 2. Resize (保持宽高比 + padding)
        img = self.letterbox(img, self.input_size)

        # 3. 归一化
        img = img.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std

        # 4. HWC → CHW
        img = img.transpose(2, 0, 1)

        # 5. 添加 batch 维度
        img = np.expand_dims(img, 0)

        return img.astype(np.float32)

    def letterbox(self, img, target_size, color=(114, 114, 114)):
        h, w = img.shape[:2]
        th, tw = target_size
        scale = min(th / h, tw / w)
        nh, nw = int(h * scale), int(w * scale)

        img_resized = cv2.resize(img, (nw, nh))
        canvas = np.full((th, tw, 3), color, dtype=np.uint8)
        canvas[(th - nh) // 2:(th - nh) // 2 + nh,
               (tw - nw) // 2:(tw - nw) // 2 + nw] = img_resized
        return canvas
```

### 4.2 后处理 (分类)

```python
class ClassificationPostprocessor:
    def __init__(self, labels_file=None):
        self.labels = self._load_labels(labels_file) if labels_file else None

    def __call__(self, output, top_k=5):
        probs = np.exp(output) / np.exp(output).sum()  # softmax
        top_indices = np.argsort(probs[0])[-top_k:][::-1]

        results = []
        for idx in top_indices:
            label = self.labels[idx] if self.labels else str(idx)
            results.append({'label': label, 'score': float(probs[0][idx])})
        return results
```

### 4.3 后处理 (检测 - YOLO)

```python
class YOLOPostprocessor:
    def __init__(self, conf_threshold=0.5, iou_threshold=0.4):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    def __call__(self, output, original_size, input_size=(640, 640)):
        predictions = output[0]

        # 过滤低置信度
        mask = predictions[:, 4] > self.conf_threshold
        predictions = predictions[mask]

        if len(predictions) == 0:
            return []

        # 提取框、分数、类别
        boxes = predictions[:, :4]
        scores = predictions[:, 4]
        classes = predictions[:, 5].astype(int)

        # NMS
        keep = self.nms(boxes, scores, self.iou_threshold)
        boxes = boxes[keep]
        scores = scores[keep]
        classes = classes[keep]

        # 缩放回原图
        oh, ow = original_size
        ih, iw = input_size
        scale = min(ih / oh, iw / ow)
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - (iw - ow * scale) / 2) / scale
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - (ih - oh * scale) / 2) / scale

        return [{'box': b.tolist(), 'score': float(s), 'class': int(c)}
                for b, s, c in zip(boxes, scores, classes)]

    def nms(self, boxes, scores, iou_threshold):
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            order = order[1:][iou <= iou_threshold]
        return keep
```

---

## 五、性能基准测试

### 5.1 延迟与吞吐量

```python
import time

def benchmark(session, input_data, warmup=10, runs=100):
    # Warmup
    for _ in range(warmup):
        session.run(None, {'input': input_data})

    # 测延迟
    latencies = []
    for _ in range(runs):
        start = time.perf_counter()
        session.run(None, {'input': input_data})
        latencies.append((time.perf_counter() - start) * 1000)

    latencies = np.array(latencies)
    print(f'Latency: mean={latencies.mean():.2f}ms, '
          f'p50={np.percentile(latencies, 50):.2f}ms, '
          f'p95={np.percentile(latencies, 95):.2f}ms, '
          f'p99={np.percentile(latencies, 99):.2f}ms')

    # 测吞吐量
    throughput = 1000 / latencies.mean()  # QPS
    print(f'Throughput: {throughput:.1f} QPS')
```

---

## 本日关键词

`TensorRT`, `engine`, `FP16推理`, `INT8校准`, `NCNN`, `MNN`, `TFLite`, `前处理`, `后处理`, `letterbox`, `NMS`, `letterbox`, `IOBinding`, `延迟`, `吞吐量`, `QPS`, `p99延迟`, `边端部署`
