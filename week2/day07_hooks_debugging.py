import torch
import torch.nn as nn


def demo_tensor_hook():
    print("=" * 60)
    print("1. Tensor 级别 register_hook")
    print("=" * 60)

    x = torch.tensor([1.0, -2.0, 3.0], requires_grad=True)

    hooks = []
    def print_grad(grad):
        print(f"  梯度值: {grad}")
        return grad

    h = x.register_hook(print_grad)
    hooks.append(h)

    y = (x ** 2).sum()
    y.backward()

    h.remove()

    print("\n--- 修改梯度 ---")
    x2 = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    def scale_grad(grad):
        return grad * 0.1

    h2 = x2.register_hook(scale_grad)
    y2 = (x2 ** 2).sum()
    y2.backward()
    print(f"缩放后梯度: {x2.grad}")
    print(f"原始梯度应为: {2 * torch.tensor([1., 2., 3.])}")
    h2.remove()
    print()


def demo_module_backward_hook():
    print("=" * 60)
    print("2. Module 级别 register_full_backward_hook")
    print("=" * 60)

    layer = nn.Linear(5, 3)

    def backward_hook(module, grad_input, grad_output):
        print(f"  {module.__class__.__name__} backward:")
        print(f"    grad_input shapes: {[g.shape if g is not None else None for g in grad_input]}")
        print(f"    grad_output shapes: {[g.shape if g is not None else None for g in grad_output]}")

    handle = layer.register_full_backward_hook(backward_hook)

    x = torch.randn(2, 5, requires_grad=True)
    y = layer(x)
    loss = y.sum()
    loss.backward()

    handle.remove()
    print()


def demo_forward_hook():
    print("=" * 60)
    print("3. Module 级别 register_forward_hook")
    print("=" * 60)

    model = nn.Sequential(
        nn.Linear(10, 5),
        nn.ReLU(),
        nn.Linear(5, 2),
    )

    activations = {}

    def save_activation(name):
        def hook(module, input, output):
            activations[name] = output.detach()
            print(f"  {name}: output shape={output.shape}, mean={output.mean():.4f}")
        return hook

    handles = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.ReLU)):
            h = module.register_forward_hook(save_activation(name))
            handles.append(h)

    x = torch.randn(4, 10)
    output = model(x)

    print(f"\n捕获的激活值:")
    for name, act in activations.items():
        print(f"  {name}: {act.shape}")

    for h in handles:
        h.remove()
    print()


def demo_gradient_debugging():
    print("=" * 60)
    print("4. 梯度消失/爆炸断点定位")
    print("=" * 60)

    class DeepModel(nn.Module):
        def __init__(self, depth=20, dim=64):
            super().__init__()
            layers = []
            for _ in range(depth):
                layers.append(nn.Linear(dim, dim))
                layers.append(nn.Sigmoid())
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x).sum()

    model = DeepModel(depth=20, dim=64)

    grad_stats = {}
    def monitor_grad(module, grad_input, grad_output):
        for i, g in enumerate(grad_output):
            if g is not None:
                name = module.__class__.__name__
                grad_norm = g.norm().item()
                grad_stats[f"{name}_grad_out_{i}"] = grad_norm
                if grad_norm < 1e-7:
                    print(f"  ⚠️ {name} 输出梯度接近零: {grad_norm:.2e}")
                elif grad_norm > 1000:
                    print(f"  ⚠️ {name} 输出梯度爆炸: {grad_norm:.2e}")

    handles = []
    for module in model.modules():
        if isinstance(module, nn.Linear):
            h = module.register_full_backward_hook(monitor_grad)
            handles.append(h)

    x = torch.randn(4, 64)
    output = model(x)
    output.backward()

    print("\n各层梯度范数 (Sigmoid 深网络容易梯度消失):")
    norms = list(grad_stats.values())
    for i, n in enumerate(norms[:5]):
        print(f"  Layer {i}: {n:.6f}")
    print(f"  ...")
    for i, n in enumerate(norms[-3:], len(norms)-3):
        print(f"  Layer {i}: {n:.6f}")

    for h in handles:
        h.remove()
    print()


def demo_gradient_clipping_monitor():
    print("=" * 60)
    print("5. 梯度裁剪 + 监控完整示例")
    print("=" * 60)

    model = nn.Sequential(nn.Linear(10, 50), nn.ReLU(), nn.Linear(50, 10))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    grad_norms = []
    def record_grad_norm(module, grad_input, grad_output):
        for g in grad_output:
            if g is not None:
                grad_norms.append(g.norm().item())

    handles = []
    for module in model.modules():
        if isinstance(module, nn.Linear):
            h = module.register_full_backward_hook(record_grad_norm)
            handles.append(h)

    for step in range(5):
        x = torch.randn(16, 10)
        y = torch.randint(0, 10, (16,))

        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)

        grad_norms.clear()
        loss.backward()

        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        print(f"Step {step}: loss={loss.item():.4f}, grad_norm_before_clip={total_norm:.4f}")

        optimizer.step()

    for h in handles:
        h.remove()
    print()


def demo_hook_for_modification():
    print("=" * 60)
    print("6. 使用 Hook 修改梯度/激活")
    print("=" * 60)

    print("--- 修改梯度 (梯度裁剪在特定层) ---")
    model = nn.Linear(5, 3)

    def clip_grad_hook(module, grad_input, grad_output):
        return tuple(g.clamp(-0.5, 0.5) if g is not None else g for g in grad_input)

    handle = model.register_full_backward_hook(clip_grad_hook)

    x = torch.randn(2, 5, requires_grad=True)
    y = model(x).sum()
    y.backward()
    print(f"裁剪后 x.grad: {x.grad}")
    print(f"值范围: [{x.grad.min():.4f}, {x.grad.max():.4f}]")

    handle.remove()

    print("\n--- 修改激活 (注入噪声) ---")
    model2 = nn.Linear(5, 3)

    def noise_injection(module, input, output):
        if module.training:
            noise = torch.randn_like(output) * 0.1
            return output + noise
        return output

    handle2 = model2.register_forward_hook(noise_injection)

    model2.train()
    x2 = torch.randn(2, 5)
    out_train = model2(x2)

    model2.eval()
    out_eval = model2(x2)

    print(f"训练模式输出 (有噪声): {out_train[0, :3]}")
    print(f"评估模式输出 (无噪声): {out_eval[0, :3]}")

    handle2.remove()
    print()


if __name__ == "__main__":
    demo_tensor_hook()
    demo_module_backward_hook()
    demo_forward_hook()
    demo_gradient_debugging()
    demo_gradient_clipping_monitor()
    demo_hook_for_modification()
