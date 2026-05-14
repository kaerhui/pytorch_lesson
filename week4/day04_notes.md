# Day 4：多模态大模型应用

---

## 一、多模态模型概述

### 1.1 什么是多模态模型

处理多种输入模态 (文本、图像、音频、视频) 的模型：

```
多模态模型
├── 视觉-语言 (Vision-Language)
│   ├── CLIP (对比学习)
│   ├── BLIP/BLIP2 (生成式)
│   ├── LLaVA (大语言模型+视觉)
│   └── Qwen-VL (通义千问视觉)
├── 视觉-语言-音频
│   └── ImageBind (统一嵌入)
└── 多模态大语言模型 (MLLM)
    ├── GPT-4V
    ├── Gemini
    └── Qwen-VL-Max
```

### 1.2 核心架构

```
多模态大模型架构:
┌─────────────┐
│  文本输入    │ → Text Encoder → 文本嵌入
├─────────────┤                    ↓
│  图像输入    │ → Vision Encoder → 视觉嵌入 → 融合 → LLM → 输出
├─────────────┤                    ↑
│  其他模态    │ → Modality Encoder → 嵌入
└─────────────┘

关键组件:
1. Vision Encoder: 提取视觉特征 (ViT)
2. Modality Projection: 对齐不同模态的嵌入空间
3. LLM Backbone: 理解和生成文本
```

---

## 二、Vision Transformer (ViT)

### 2.1 ViT 核心思想

```
将图像当作"句子"处理:
1. 图像 → Patch → Token (类似文本中的词)
2. 加入位置编码
3. 送入 Transformer Encoder

图像 (224×224×3)
  → Patch Embedding (16×16 patch → 768 dim)
  → 196 个 Token + 1 个 CLS Token
  → Transformer Encoder (12 层)
  → CLS Token → 分类头
```

### 2.2 ViT 实现

```python
import torch
import torch.nn as nn

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)                    # (B, 768, 14, 14)
        x = x.flatten(2).transpose(1, 2)   # (B, 196, 768)
        return x

class ViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, embed_dim=768, depth=12, num_heads=12):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, 3, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim))

        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=embed_dim * 4,
                dropout=0.1,
                activation='gelu',
                batch_first=True,
            ) for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)                           # (B, 196, 768)
        cls_tokens = self.cls_token.expand(B, -1, -1)     # (B, 1, 768)
        x = torch.cat([cls_tokens, x], dim=1)             # (B, 197, 768)
        x = x + self.pos_embed                            # 加位置编码

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        return x[:, 0]  # 返回 CLS Token
```

---

## 三、CLIP 模型

### 3.1 CLIP 核心思想

```
对比学习 (Contrastive Learning):
1. 图像 → Image Encoder → 图像嵌入 I
2. 文本 → Text Encoder → 文本嵌入 T
3. 最大化匹配对的相似度: I·T^T
4. 最小化非匹配对的相似度

损失函数: InfoNCE (对称交叉熵)
  L = L_image→text + L_text→image
  L_image→text = -log(exp(I_i·T_i/τ) / Σ_j exp(I_i·T_j/τ))
```

### 3.2 CLIP 使用 (HuggingFace)

```python
from transformers import CLIPModel, CLIPProcessor

model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32')
processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')

# 零样本分类
from PIL import Image
image = Image.open('cat.jpg')
texts = ['a photo of a cat', 'a photo of a dog', 'a photo of a car']

inputs = processor(text=texts, images=image, return_tensors='pt', padding=True)
outputs = model(**inputs)

logits_per_image = outputs.logits_per_image  # 图像→文本相似度
probs = logits_per_image.softmax(dim=1)      # 概率分布
```

---

## 四、Cross-Attention 融合

### 4.1 Cross-Attention 原理

```
Self-Attention:  Q, K, V 来自同一序列
Cross-Attention: Q 来自序列A, K, V 来自序列B

在多模态中:
  Q = 文本特征 (查询)
  K, V = 视觉特征 (键值)

  文本通过 Cross-Attention "看" 图像
```

### 4.2 Cross-Attention 实现

```python
class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, context):
        """
        x: (B, N_q, D) 查询序列 (文本)
        context: (B, N_kv, D) 上下文序列 (视觉)
        """
        B, N_q, _ = x.shape
        N_kv = context.shape[1]

        q = self.q_proj(x).reshape(B, N_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(context).reshape(B, N_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(context).reshape(B, N_kv, self.num_heads, self.head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B, N_q, -1)
        out = self.proj(out)
        return out
```

### 4.3 Perceiver Resampler (Flamingo)

```python
class PerceiverResampler(nn.Module):
    """将可变长度的视觉特征压缩为固定数量的 Token"""
    def __init__(self, dim, num_latents=64, num_heads=8, depth=4):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, num_latents, dim))
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'cross_attn': CrossAttention(dim, num_heads),
                'self_attn': nn.MultiheadAttention(dim, num_heads, batch_first=True),
                'norm1': nn.LayerNorm(dim),
                'norm2': nn.LayerNorm(dim),
                'norm3': nn.LayerNorm(dim),
            }) for _ in range(depth)
        ])

    def forward(self, vision_features):
        B = vision_features.shape[0]
        x = self.latents.expand(B, -1, -1)

        for layer in self.layers:
            x = x + layer.cross_attn(layer.norm1(x), vision_features)
            x = x + layer.self_attn(layer.norm2(x), layer.norm2(x), layer.norm2(x))[0]
            x = layer.norm3(x)

        return x  # (B, num_latents, dim) - 固定长度
```

---

## 五、LLaVA 架构

### 5.1 LLaVA 流程

```
1. 图像 → CLIP ViT → 视觉特征 (576 tokens)
2. 视觉特征 → MLP Projection → 视觉嵌入
3. 视觉嵌入 + 文本 Token → LLaMA → 生成文本

关键设计:
- 视觉投影层: 2 层 MLP (768 → 4096)
- 视觉 Token 插入文本 Token 中间
- LLM 作为推理引擎
```

### 5.2 简化 LLaVA 实现

```python
class LlavaProjector(nn.Module):
    def __init__(self, vision_dim=768, llm_dim=4096):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(vision_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, vision_features):
        return self.mlp(vision_features)

class SimpleLlava(nn.Module):
    def __init__(self, vision_encoder, projector, llm, tokenizer):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.projector = projector
        self.llm = llm
        self.tokenizer = tokenizer

    def forward(self, images, text_ids):
        # 1. 提取视觉特征
        vision_features = self.vision_encoder(images)  # (B, N, D_v)

        # 2. 投影到 LLM 空间
        vision_embeds = self.projector(vision_features)  # (B, N, D_llm)

        # 3. 获取文本嵌入
        text_embeds = self.llm.get_input_embeddings()(text_ids)  # (B, L, D_llm)

        # 4. 拼接视觉和文本嵌入
        inputs_embeds = torch.cat([vision_embeds, text_embeds], dim=1)

        # 5. LLM 生成
        outputs = self.llm(inputs_embeds=inputs_embeds)
        return outputs.logits
```

---

## 六、多模态微调

### 6.1 微调策略

| 策略 | 冻结部分 | 可训练参数 | 效果 |
|------|----------|-----------|------|
| 全参数微调 | 无 | 全部 | 最好但最贵 |
| 冻结视觉编码器 | ViT | LLM + Projector | 性价比高 |
| LoRA | 全部 | LoRA 参数 | 最省显存 |
| 冻结 LLM | LLM | Projector | 最快但效果有限 |

### 6.2 多模态 LoRA

```python
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=['q_proj', 'v_proj'],  # 只对 Q, V 做 LoRA
    lora_dropout=0.05,
    bias='none',
    task_type='CAUSAL_LM',
)

model = get_peft_model(llm, lora_config)
model.print_trainable_parameters()
# trainable: 0.1% of total parameters
```

---

## 本日关键词

`ViT`, `PatchEmbedding`, `CLIP`, `对比学习`, `InfoNCE`, `零样本分类`, `Cross-Attention`, `PerceiverResampler`, `LLaVA`, `视觉投影层`, `多模态融合`, `LoRA微调`, `MLLM`, `视觉Token`, `CLSToken`, `位置编码`
