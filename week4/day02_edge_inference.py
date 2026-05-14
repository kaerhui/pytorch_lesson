import torch
import torch.nn as nn
import numpy as np
import os
import tempfile
import time


class DetectionModel(nn.Module):
    def __init__(self, num_classes=10, num_anchors=3):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)),
        )
        self.head = nn.Conv2d(64, num_anchors * (5 + num_classes), 1)

    def forward(self, x):
        features = self.backbone(x)
        predictions = self.head(features)
        return predictions


class ClassificationModel(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def demo_preprocessing():
    print("=" * 60)
    print("1. 推理前处理 (Preprocessing)")
    print("=" * 60)

    print("--- 图像预处理流水线 ---")
    print("1. 读取图像 (cv2/PIL)")
    print("2. Resize 到模型输入尺寸")
    print("3. 颜色空间转换 (BGR→RGB)")
    print("4. 归一化到 [0, 1]")
    print("5. 标准化 (mean/std)")
    print("6. 转置 HWC → CHW")
    print("7. 添加 batch 维度")
    print()

    def preprocess_image(image, input_size=(640, 640)):
        if isinstance(image, np.ndarray):
            image = image.astype(np.float32) / 255.0
            image = np.transpose(image, (2, 0, 1))
            image = np.expand_dims(image, 0)
        return image

    fake_image = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
    processed = preprocess_image(fake_image)
    print(f"原始图像: {fake_image.shape}")
    print(f"预处理后: {processed.shape}")
    print()


def demo_postprocessing():
    print("=" * 60)
    print("2. 推理后处理 (Postprocessing)")
    print("=" * 60)

    print("--- 目标检测后处理 ---")
    print("1. 解码预测框 (xywh → xyxy)")
    print("2. 置信度过滤 (conf < threshold → 丢弃)")
    print("3. 类别确定 (取最大概率类别)")
    print("4. NMS 非极大值抑制 (去除重叠框)")
    print()

    def nms(boxes, scores, iou_threshold=0.4):
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []

        while order.size > 0:
            i = order[0]
            keep.append(i)
            if order.size == 1:
                break

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            inter = w * h

            iou = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]

        return keep

    num_boxes = 20
    boxes = np.random.rand(num_boxes, 4).astype(np.float32)
    boxes[:, 2] += boxes[:, 0]
    boxes[:, 3] += boxes[:, 1]
    scores = np.random.rand(num_boxes).astype(np.float32)

    keep = nms(boxes, scores, iou_threshold=0.4)
    print(f"NMS 前: {num_boxes} 个框")
    print(f"NMS 后: {len(keep)} 个框")
    print()


def demo_pipeline():
    print("=" * 60)
    print("3. 完整推理流水线")
    print("=" * 60)

    class InferencePipeline:
        def __init__(self, model, device='cpu'):
            self.model = model
            self.device = device
            self.model.to(device)
            self.model.eval()

        def preprocess(self, image):
            if isinstance(image, np.ndarray):
                tensor = torch.from_numpy(image).float() / 255.0
                tensor = tensor.permute(2, 0, 1).unsqueeze(0)
            else:
                tensor = image
            return tensor.to(self.device)

        @torch.no_grad()
        def inference(self, tensor):
            return self.model(tensor)

        def postprocess(self, output):
            if isinstance(output, torch.Tensor):
                probs = torch.softmax(output, dim=1)
                confidence, pred_class = probs.max(1)
                return pred_class.item(), confidence.item()
            return output

        def __call__(self, image):
            tensor = self.preprocess(image)
            output = self.inference(tensor)
            result = self.postprocess(output)
            return result

    model = ClassificationModel()
    pipeline = InferencePipeline(model)

    fake_image = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
    pred_class, confidence = pipeline(fake_image)
    print(f"预测类别: {pred_class}, 置信度: {confidence:.4f}")

    print("\n--- 流水线性能分析 ---")
    times = {'preprocess': [], 'inference': [], 'postprocess': []}

    for _ in range(50):
        start = time.time()
        tensor = pipeline.preprocess(fake_image)
        times['preprocess'].append(time.time() - start)

        start = time.time()
        output = pipeline.inference(tensor)
        times['inference'].append(time.time() - start)

        start = time.time()
        pipeline.postprocess(output)
        times['postprocess'].append(time.time() - start)

    for stage, t_list in times.items():
        avg_ms = np.mean(t_list) * 1000
        print(f"  {stage}: {avg_ms:.2f}ms")
    print()


def demo_multi_model_pipeline():
    print("=" * 60)
    print("4. 多模型串联流水线 (检测+分类)")
    print("=" * 60)

    print("流水线: YOLO 检测 → 裁剪 ROI → 分类器识别")
    print()
    print("步骤:")
    print("  1. 输入图像 → YOLO 检测 → 得到检测框")
    print("  2. 根据检测框裁剪 ROI 区域")
    print("  3. ROI 区域 → 分类器 → 得到细粒度类别")
    print("  4. 合并检测结果和分类结果")
    print()

    det_model = DetectionModel()
    cls_model = ClassificationModel()
    det_model.eval()
    cls_model.eval()

    fake_image = torch.randn(1, 3, 64, 64)

    with torch.no_grad():
        det_output = det_model(fake_image)
        print(f"检测输出: {det_output.shape}")

        roi = torch.randn(1, 3, 32, 32)
        cls_output = cls_model(roi)
        print(f"分类输出: {cls_output.shape}")

    print("\n--- 多模型 ONNX 导出 ---")
    det_path = os.path.join(tempfile.gettempdir(), "detection.onnx")
    cls_path = os.path.join(tempfile.gettempdir(), "classification.onnx")

    torch.onnx.export(det_model, fake_image, det_path, opset_version=14)
    torch.onnx.export(cls_model, roi, cls_path, opset_version=14)

    print(f"检测模型: {det_path}")
    print(f"分类模型: {cls_path}")
    print()


def demo_tensorrt_comparison():
    print("=" * 60)
    print("5. TensorRT 加速对比")
    print("=" * 60)

    print("PyTorch → TensorRT 部署流程:")
    print()
    print("方式一: ONNX → trtexec")
    print("  $ trtexec --onnx=model.onnx --saveEngine=model.engine --fp16")
    print()
    print("方式二: torch2trt")
    print("""
from torch2trt import torch2trt
model_trt = torch2trt(model, [example_input], fp16_mode=True)
output = model_trt(input)  # 使用方式与 PyTorch 相同
""")
    print("方式三: Torch-TensorRT")
    print("""
import torch_tensorrt
model_trt = torch_tensorrt.compile(model,
    inputs=[torch_tensorrt.Input((1, 3, 224, 224))],
    enabled_precisions={torch.float, torch.half},
)
""")

    print("--- 典型加速比 (ResNet50, batch=1) ---")
    results = [
        ("PyTorch FP32", 7.2, 1.0),
        ("ONNX Runtime FP32", 5.8, 1.24),
        ("ONNX Runtime FP16", 3.5, 2.06),
        ("TensorRT FP32", 4.1, 1.76),
        ("TensorRT FP16", 2.3, 3.13),
        ("TensorRT INT8", 1.4, 5.14),
    ]

    print(f"  {'方案':>25} | {'延迟(ms)':>10} | {'加速比':>8}")
    for name, latency, speedup in results:
        print(f"  {name:>25} | {latency:>10.1f} | {speedup:>7.2f}x")

    print("\n--- INT8 量化注意事项 ---")
    print("  1. 需要校准数据集 (代表性数据)")
    print("  2. 精度可能有 1-3% 下降")
    print("  3. 某些层对量化敏感 (如最后一层分类器)")
    print("  4. 部分算子可能不支持 INT8, 回退到 FP16")
    print()


if __name__ == "__main__":
    demo_preprocessing()
    demo_postprocessing()
    demo_pipeline()
    demo_multi_model_pipeline()
    demo_tensorrt_comparison()
