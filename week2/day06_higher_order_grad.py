import torch
import torch.nn as nn


def demo_higher_order_gradients():
    print("=" * 60)
    print("1. 高阶导数")
    print("=" * 60)

    x = torch.tensor([2.0], requires_grad=True)
    y = x ** 3

    grad1 = torch.autograd.grad(y, x, create_graph=True)[0]
    print(f"y = x^3")
    print(f"一阶导数 dy/dx = {grad1.item()} (理论值: 3*4=12)")

    grad2 = torch.autograd.grad(grad1, x, create_graph=True)[0]
    print(f"二阶导数 d²y/dx² = {grad2.item()} (理论值: 6*2=12)")

    grad3 = torch.autograd.grad(grad2, x)[0]
    print(f"三阶导数 d³y/dx³ = {grad3.item()} (理论值: 6)")
    print()


def demo_gradient_penalty():
    print("=" * 60)
    print("2. 梯度惩罚 (WGAN-GP)")
    print("=" * 60)

    def gradient_penalty(discriminator, real_data, fake_data, lambda_gp=10):
        alpha = torch.rand(real_data.size(0), 1)
        alpha = alpha.expand_as(real_data)
        interpolated = alpha * real_data + (1 - alpha) * fake_data
        interpolated.requires_grad_(True)

        d_interpolated = discriminator(interpolated)

        gradients = torch.autograd.grad(
            outputs=d_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(d_interpolated),
            create_graph=True,
            retain_graph=True,
        )[0]

        gradients = gradients.view(gradients.size(0), -1)
        gradient_norm = gradients.norm(2, dim=1)
        penalty = lambda_gp * ((gradient_norm - 1) ** 2).mean()
        return penalty

    discriminator = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 1))
    real = torch.randn(8, 10)
    fake = torch.randn(8, 10)

    gp = gradient_penalty(discriminator, real, fake)
    print(f"梯度惩罚值: {gp.item():.4f}")
    print()


def demo_grad_check():
    print("=" * 60)
    print("3. torch.autograd.gradcheck 梯度检查")
    print("=" * 60)

    def simple_func(x):
        return (x ** 3).sum()

    x = torch.randn(5, dtype=torch.float64, requires_grad=True)
    check = torch.autograd.gradcheck(simple_func, x, eps=1e-6, atol=1e-4)
    print(f"gradcheck 结果: {check}")

    class CustomExp(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return torch.exp(x)

        @staticmethod
        def backward(ctx, grad_output):
            x, = ctx.saved_tensors
            return grad_output * torch.exp(x)

    x2 = torch.randn(5, dtype=torch.float64, requires_grad=True)
    check2 = torch.autograd.gradcheck(CustomExp.apply, x2, eps=1e-6, atol=1e-4)
    print(f"CustomExp gradcheck: {check2}")
    print()


def demo_create_graph():
    print("=" * 60)
    print("4. create_graph=True 详解")
    print("=" * 60)

    x = torch.tensor([3.0], requires_grad=True)

    print("--- create_graph=False (默认) ---")
    y = x ** 2
    grad = torch.autograd.grad(y, x, create_graph=False)[0]
    print(f"梯度: {grad.item}, requires_grad: {grad.requires_grad}")
    try:
        torch.autograd.grad(grad, x)
    except RuntimeError as e:
        print(f"无法求二阶导: {e}")

    print("\n--- create_graph=True ---")
    y2 = x ** 2
    grad2 = torch.autograd.grad(y2, x, create_graph=True)[0]
    print(f"梯度: {grad2.item}, requires_grad: {grad2.requires_grad}")
    grad2_of_grad2 = torch.autograd.grad(grad2, x)[0]
    print(f"二阶导数: {grad2_of_grad2.item()} (理论值: 2)")
    print()


def demo_profiler():
    print("=" * 60)
    print("5. torch.autograd.profiler 性能分析")
    print("=" * 60)

    model = nn.Sequential(nn.Linear(100, 50), nn.ReLU(), nn.Linear(50, 10))
    x = torch.randn(32, 100)

    with torch.autograd.profiler.profile() as prof:
        output = model(x)
        loss = output.sum()
        loss.backward()

    print("CPU 时间 Top 10:")
    print(prof.key_averages().table(sort_by='cpu_time_total', row_limit=10))

    print("\n--- 使用 record_shapes ---")
    with torch.autograd.profiler.profile(record_shapes=True) as prof2:
        output = model(x)
        loss = output.sum()
        loss.backward()

    print(prof2.key_averages().table(sort_by='cpu_time_total', row_limit=5))
    print()


def demo_grad_and_backward_comparison():
    print("=" * 60)
    print("6. torch.autograd.grad vs .backward() 对比")
    print("=" * 60)

    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = x ** 2

    print("--- torch.autograd.grad ---")
    grads = torch.autograd.grad(y.sum(), x)
    print(f"返回值: {grads}")
    print(f"x.grad: {x.grad} (grad 不会自动填充 .grad)")

    print("\n--- .backward() ---")
    x2 = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y2 = x2 ** 2
    y2.sum().backward()
    print(f"x2.grad: {x2.grad} (backward 自动填充 .grad)")

    print("\n--- 多输出求梯度 ---")
    x3 = torch.tensor([2.0], requires_grad=True)
    y3 = x3 ** 2
    z3 = x3 ** 3

    grad_y = torch.autograd.grad(y3, x3, retain_graph=True)[0]
    grad_z = torch.autograd.grad(z3, x3)[0]
    print(f"dy/dx = {grad_y.item()} (理论: 2x=4)")
    print(f"dz/dx = {grad_z.item()} (理论: 3x²=12)")
    print()


if __name__ == "__main__":
    demo_higher_order_gradients()
    demo_gradient_penalty()
    demo_grad_check()
    demo_create_graph()
    demo_profiler()
    demo_grad_and_backward_comparison()
