import torch
import torch.nn as nn


def demo_setattr_interception():
    print("=" * 60)
    print("1. __setattr__ 拦截机制")
    print("=" * 60)

    class MyModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(3, 4))
            self.linear = nn.Linear(4, 2)
            self.register_buffer('mask', torch.ones(3, 4))
            self.some_value = 42

    m = MyModule()
    print(f"_parameters: {list(m._parameters.keys())}")
    print(f"_modules: {list(m._modules.keys())}")
    print(f"_buffers: {list(m._buffers.keys())}")
    print(f"普通属性 some_value: {m.some_value}")
    print()


def demo_register_buffer_vs_parameter():
    print("=" * 60)
    print("2. register_buffer vs register_parameter")
    print("=" * 60)

    class Demo(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(5, 3))
            self.register_buffer('running_mean', torch.zeros(5))
            self.register_buffer('persistent_buf', torch.ones(5), persistent=True)
            self.register_buffer('temp_buf', torch.zeros(5), persistent=False)

    m = Demo()
    print("parameters():")
    for name, p in m.named_parameters():
        print(f"  {name}: shape={p.shape}, requires_grad={p.requires_grad}")

    print("\nbuffers():")
    for name, b in m.named_buffers():
        print(f"  {name}: shape={b.shape}, requires_grad={b.requires_grad}")

    print("\nstate_dict (只含 persistent buffers):")
    for key in m.state_dict():
        print(f"  {key}")
    print()


def demo_traversal_methods():
    print("=" * 60)
    print("3. children() vs modules() 遍历方法")
    print("=" * 60)

    model = nn.Sequential(
        nn.Linear(10, 5),
        nn.ReLU(),
        nn.Sequential(
            nn.Linear(5, 3),
            nn.ReLU(),
        ),
        nn.Linear(3, 2),
    )

    print("children() — 直接子模块:")
    for child in model.children():
        print(f"  {child.__class__.__name__}")

    print("\nmodules() — 所有模块(递归):")
    for module in model.modules():
        print(f"  {module.__class__.__name__}")

    print("\nnamed_parameters() — 所有参数:")
    for name, param in model.named_parameters():
        print(f"  {name}: {param.shape}")

    print("\nnamed_children() vs named_modules():")
    print(f"  children 数量: {len(list(model.named_children()))}")
    print(f"  modules 数量: {len(list(model.named_modules()))}")
    print()


def demo_module_apply():
    print("=" * 60)
    print("4. apply() 方法：递归修改所有子模块")
    print("=" * 60)

    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
            print(f"  初始化 {m.__class__.__name__}: {m.weight.shape}")

    model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))
    print("apply 初始化:")
    model.apply(init_weights)

    def count_params(m):
        if isinstance(m, nn.Linear):
            print(f"  {m.__class__.__name__}: {m.weight.numel() + m.bias.numel()} params")

    print("\napply 统计参数:")
    model.apply(count_params)
    print()


def demo_module_to_device():
    print("=" * 60)
    print("5. Module 的 to() 方法与设备管理")
    print("=" * 60)

    model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))
    print(f"默认设备: {next(model.parameters()).device}")

    model = model.to(torch.float64)
    print(f"转换 dtype: {next(model.parameters()).dtype}")

    if torch.cuda.is_available():
        model = model.to('cuda:0')
        print(f"转移到 CUDA: {next(model.parameters()).device}")
    else:
        print("CUDA 不可用，跳过 GPU 转移")
    print()


def demo_module_repr():
    print("=" * 60)
    print("6. Module 的 __repr__ 与结构查看")
    print("=" * 60)

    class ComplexModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )
            self.decoder = nn.Sequential(
                nn.Linear(64 * 16 * 16, 256),
                nn.ReLU(),
                nn.Linear(256, 10),
            )

        def forward(self, x):
            x = self.encoder(x)
            x = x.view(x.size(0), -1)
            return self.decoder(x)

    model = ComplexModel()
    print(model)
    print(f"\n总参数量: {sum(p.numel() for p in model.parameters()):,}")
    print()


if __name__ == "__main__":
    demo_setattr_interception()
    demo_register_buffer_vs_parameter()
    demo_traversal_methods()
    demo_module_apply()
    demo_module_to_device()
    demo_module_repr()
