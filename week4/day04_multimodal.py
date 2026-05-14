import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SimpleViT(nn.Module):
    def __init__(self, image_size=32, patch_size=4, in_channels=3, num_classes=10,
                 embed_dim=64, num_heads=4, num_layers=4):
        super().__init__()
        self.patch_size = patch_size
        num_patches = (image_size // patch_size) ** 2
        patch_dim = in_channels * patch_size * patch_size

        self.patch_embed = nn.Linear(patch_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        self.transformer = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        B = x.shape[0]
        p = self.patch_size

        patches = x.unfold(2, p, p).unfold(3, p, p)
        patches = patches.contiguous().view(B, -1, 3 * p * p)

        tokens = self.patch_embed(patches)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)
        tokens = tokens + self.pos_embed

        for block in self.transformer:
            tokens = block(tokens)

        cls_output = self.norm(tokens[:, 0])
        return self.head(cls_output)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        B, N, C = x.shape
        q = self.q_proj(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.out_proj(out)


class CrossAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, text_features, image_features):
        B = text_features.shape[0]
        N_t = text_features.shape[1]
        N_i = image_features.shape[1]

        q = self.q_proj(text_features).reshape(B, N_t, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(image_features).reshape(B, N_i, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(image_features).reshape(B, N_i, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B, N_t, -1)
        out = self.out_proj(out)
        return self.norm(text_features + out)


def demo_vit_architecture():
    print("=" * 60)
    print("1. ViT (Vision Transformer) 架构详解")
    print("=" * 60)

    model = SimpleViT(image_size=32, patch_size=4, num_classes=10)
    x = torch.randn(4, 3, 32, 32)
    output = model(x)

    print(f"输入: {x.shape}")
    print(f"输出: {output.shape}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {total_params:,}")

    print("\n--- ViT 核心组件 ---")
    print("1. Patch Embedding: 将图像切分为 patch, 线性映射")
    print(f"   32x32 图像, patch_size=4 → {(32//4)**2} 个 patch")
    print("2. Position Embedding: 位置编码 (可学习)")
    print("3. CLS Token: 分类 token, 聚合全局信息")
    print("4. Transformer Encoder: 多层自注意力 + MLP")
    print("5. Classification Head: CLS token → 类别预测")
    print()


def demo_cross_attention():
    print("=" * 60)
    print("2. Cross-Attention 机制 (多模态核心)")
    print("=" * 60)

    embed_dim = 64
    num_heads = 4
    cross_attn = CrossAttention(embed_dim, num_heads)

    text_features = torch.randn(2, 10, embed_dim)
    image_features = torch.randn(2, 49, embed_dim)

    output = cross_attn(text_features, image_features)
    print(f"文本特征: {text_features.shape} (2 个样本, 10 个 token)")
    print(f"图像特征: {image_features.shape} (2 个样本, 49 个 patch)")
    print(f"Cross-Attention 输出: {output.shape}")

    print("\n--- Self-Attention vs Cross-Attention ---")
    print("Self-Attention:  Q, K, V 来自同一输入")
    print("  文本关注文本自身, 图像关注图像自身")
    print()
    print("Cross-Attention: Q 来自一个模态, K/V 来自另一个模态")
    print("  文本 (Q) 关注图像 (K,V) → 文本获取视觉信息")
    print("  这是多模态融合的核心机制")
    print()


def demo_multimodal_architecture():
    print("=" * 60)
    print("3. 多模态大模型架构 (Qwen-VL / GLM-4.5V)")
    print("=" * 60)

    print("--- 架构概览 ---")
    print()
    print("输入: 图像 + 文本指令")
    print()
    print("  图像 → ViT Encoder → 图像 Token 序列")
    print("                              ↓")
    print("  文本 → Tokenizer → Text Embedding")
    print("                              ↓")
    print("  Cross-Attention / Adapter → 融合特征")
    print("                              ↓")
    print("  LLM (大语言模型) → 生成回答")
    print()

    print("--- 训练流程 ---")
    print("1. 预训练: 大规模图文对, 学习视觉-语言对齐")
    print("2. SFT (Supervised Fine-Tuning): 指令微调, 学习遵循指令")
    print("3. RLHF (可选): 人类反馈强化学习, 对齐人类偏好")
    print()

    print("--- 关键技术 ---")
    techniques = [
        ("Vision Encoder", "ViT-L/14 或更大, 提取视觉特征"),
        ("Adapter/Projector", "将视觉特征映射到语言模型空间"),
        ("Cross-Attention", "语言模型关注视觉信息"),
        ("Position Encoding", "2D 位置编码保留空间信息"),
        ("Resolution", "动态分辨率处理不同尺寸图像"),
    ]
    for name, desc in techniques:
        print(f"  {name}: {desc}")
    print()


def demo_huggingface_transformers():
    print("=" * 60)
    print("4. HuggingFace Transformers 使用")
    print("=" * 60)

    print("--- 加载多模态模型 ---")
    print("""
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import CLIPModel, CLIPProcessor

# 方式一: 加载视觉语言模型
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2-VL-2B",
    trust_remote_code=True,
    torch_dtype=torch.float16,
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-VL-2B")

# 方式二: 加载 CLIP 模型
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
""")

    print("--- 图像问答推理 ---")
    print("""
from PIL import Image

image = Image.open("photo.jpg")
question = "这张图片里有什么?"

inputs = tokenizer(question, images=image, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=128)
answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(answer)
""")

    print("--- 模型 forward 流向 ---")
    print("""
# 1. 图像编码
image_features = model.vision_tower(pixel_values)

# 2. 视觉-语言投影
image_embeds = model.multi_modal_projector(image_features)

# 3. 拼接文本和图像 embedding
inputs_embeds = torch.cat([text_embeds, image_embeds], dim=1)

# 4. LLM 生成
outputs = model.language_model(inputs_embeds=inputs_embeds)
""")
    print()


def demo_vit_training():
    print("=" * 60)
    print("5. ViT 训练示例")
    print("=" * 60)

    model = SimpleViT(image_size=32, patch_size=4, num_classes=10)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

    print("训练配置:")
    print(f"  模型: SimpleViT (patch_size=4, embed_dim=64, 4 heads, 4 layers)")
    print(f"  优化器: AdamW (lr=1e-3, weight_decay=0.05)")
    print(f"  调度器: CosineAnnealingLR")
    print()

    for epoch in range(5):
        model.train()
        x = torch.randn(32, 3, 32, 32)
        y = torch.randint(0, 10, (32,))

        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch+1}: loss={loss.item():.4f}, lr={current_lr:.6f}")

    print("\nViT 训练注意事项:")
    print("  1. 需要大量数据 (ViT 缺少归纳偏置)")
    print("  2. 强数据增强 (RandAugment, Mixup, CutMix)")
    print("  3. Weight Decay 防止过拟合")
    print("  4. 学习率 Warmup (前 5-10 epoch)")
    print("  5. 梯度裁剪 (max_norm=1.0)")
    print()


if __name__ == "__main__":
    demo_vit_architecture()
    demo_cross_attention()
    demo_multimodal_architecture()
    demo_huggingface_transformers()
    demo_vit_training()
