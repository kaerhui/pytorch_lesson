import torch
import torch.nn as nn
import torch.nn.init as init
import math


class CustomLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        return nn.functional.linear(x, self.weight, self.bias)

    def extra_repr(self):
        return f'in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}'


class GatedLinearUnit(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.gate = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.fc(x) * torch.sigmoid(self.gate(x))


class ResidualBlock(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(features, features),
            nn.BatchNorm1d(features),
            nn.ReLU(),
            nn.Linear(features, features),
            nn.BatchNorm1d(features),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.block(x) + x)


class SelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=4):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.scale = self.head_dim ** -0.5

    def forward(self, x):
        B, N, C = x.shape
        q = self.q_proj(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.out_proj(out)


def demo_custom_linear():
    print("=" * 60)
    print("1. 自定义 Linear 层")
    print("=" * 60)

    layer = CustomLinear(10, 5)
    print(layer)
    print(f"参数: weight={layer.weight.shape}, bias={layer.bias.shape}")

    x = torch.randn(4, 10)
    out = layer(x)
    print(f"输入: {x.shape}, 输出: {out.shape}")

    print("\n--- 与 nn.Linear 对比 ---")
    ref = nn.Linear(10, 5)
    print(f"nn.Linear 参数量: {sum(p.numel() for p in ref.parameters())}")
    print(f"CustomLinear 参数量: {sum(p.numel() for p in layer.parameters())}")
    print()


def demo_parameter_vs_tensor():
    print("=" * 60)
    print("2. nn.Parameter vs 普通 Tensor")
    print("=" * 60)

    class Demo(nn.Module):
        def __init__(self):
            super().__init__()
            self.param = nn.Parameter(torch.randn(3, 4))
            self.tensor = torch.randn(3, 4)
            self.register_buffer('buffer', torch.randn(3, 4))

    m = Demo()
    print(f"nn.Parameter requires_grad: {m.param.requires_grad}")
    print(f"普通 Tensor requires_grad: {m.tensor.requires_grad}")
    print(f"Buffer requires_grad: {m.buffer.requires_grad}")

    print(f"\nparameters() 包含 param: {'param' in dict(m.named_parameters())}")
    print(f"parameters() 包含 tensor: {'tensor' in dict(m.named_parameters())}")
    print(f"state_dict() 包含 buffer: {'buffer' in m.state_dict()}")
    print(f"state_dict() 包含 tensor: {'tensor' in m.state_dict()}")
    print()


def demo_initialization():
    print("=" * 60)
    print("3. 参数初始化方法")
    print("=" * 60)

    linear = nn.Linear(100, 50)

    print("--- Kaiming 初始化 (ReLU) ---")
    init.kaiming_uniform_(linear.weight, mode='fan_in', nonlinearity='relu')
    print(f"weight mean={linear.weight.mean():.4f}, std={linear.weight.std():.4f}")

    print("\n--- Xavier 初始化 (Sigmoid/Tanh) ---")
    init.xavier_uniform_(linear.weight)
    print(f"weight mean={linear.weight.mean():.4f}, std={linear.weight.std():.4f}")

    print("\n--- 正态分布初始化 ---")
    init.normal_(linear.weight, mean=0.0, std=0.02)
    print(f"weight mean={linear.weight.mean():.4f}, std={linear.weight.std():.4f}")

    print("\n--- 不同初始化对训练的影响 ---")
    for init_name, init_fn in [
        ('kaiming', lambda m: init.kaiming_normal_(m.weight) if isinstance(m, nn.Linear) else None),
        ('xavier', lambda m: init.xavier_normal_(m.weight) if isinstance(m, nn.Linear) else None),
        ('normal_0.01', lambda m: init.normal_(m.weight, std=0.01) if isinstance(m, nn.Linear) else None),
    ]:
        model = nn.Sequential(nn.Linear(100, 50), nn.ReLU(), nn.Linear(50, 10))
        model.apply(init_fn)
        x = torch.randn(8, 100)
        with torch.no_grad():
            out = model(x)
        print(f"  {init_name}: output mean={out.mean():.4f}, std={out.std():.4f}")
    print()


def demo_advanced_custom_layers():
    print("=" * 60)
    print("4. 高级自定义层")
    print("=" * 60)

    print("--- Gated Linear Unit ---")
    glu = GatedLinearUnit(10, 5)
    x = torch.randn(4, 10)
    print(f"GLU: input={x.shape}, output={glu(x).shape}")

    print("\n--- Residual Block ---")
    res_block = ResidualBlock(64)
    x = torch.randn(4, 64)
    print(f"ResBlock: input={x.shape}, output={res_block(x).shape}")

    print("\n--- Self Attention ---")
    attn = SelfAttention(embed_dim=64, num_heads=4)
    x = torch.randn(2, 10, 64)
    print(f"SelfAttention: input={x.shape}, output={attn(x).shape}")
    print()


if __name__ == "__main__":
    demo_custom_linear()
    demo_parameter_vs_tensor()
    demo_initialization()
    demo_advanced_custom_layers()
