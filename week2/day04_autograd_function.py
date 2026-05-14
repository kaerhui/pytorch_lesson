import torch
import torch.nn as nn


class CustomReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return input.clamp(min=0)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad_input[input < 0] = 0
        return grad_input


class CustomSigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        output = torch.sigmoid(input)
        ctx.save_for_backward(output)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        output, = ctx.saved_tensors
        return grad_output * output * (1 - output)


class LinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias=None):
        ctx.save_for_backward(input, weight, bias)
        output = input.mm(weight.t())
        if bias is not None:
            output += bias
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, bias = ctx.saved_tensors
        grad_input = grad_output.mm(weight)
        grad_weight = grad_output.t().mm(input)
        grad_bias = grad_output.sum(0) if bias is not None else None
        return grad_input, grad_weight, grad_bias


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


def demo_custom_relu():
    print("=" * 60)
    print("1. 自定义 ReLU (autograd.Function)")
    print("=" * 60)

    custom_relu = CustomReLU.apply
    x = torch.randn(5, requires_grad=True)

    y = custom_relu(x)
    print(f"输入: {x}")
    print(f"输出: {y}")

    loss = y.sum()
    loss.backward()
    print(f"梯度: {x.grad}")

    print("\n--- 与 nn.ReLU 对比 ---")
    x2 = x.clone().detach().requires_grad_(True)
    y2 = nn.ReLU()(x2)
    y2.sum().backward()
    print(f"nn.ReLU 梯度: {x2.grad}")
    print(f"梯度一致: {torch.equal(x.grad, x2.grad)}")
    print()


def demo_custom_sigmoid():
    print("=" * 60)
    print("2. 自定义 Sigmoid")
    print("=" * 60)

    custom_sigmoid = CustomSigmoid.apply
    x = torch.randn(5, requires_grad=True)

    y = custom_sigmoid(x)
    print(f"输入: {x.data}")
    print(f"输出: {y.data}")

    loss = y.sum()
    loss.backward()
    print(f"梯度: {x.grad}")

    x2 = x.clone().detach().requires_grad_(True)
    y2 = torch.sigmoid(x2)
    y2.sum().backward()
    print(f"torch.sigmoid 梯度: {x2.grad}")
    print(f"梯度接近: {torch.allclose(x.grad, x2.grad, atol=1e-6)}")
    print()


def demo_custom_linear():
    print("=" * 60)
    print("3. 自定义 Linear Function (多输入)")
    print("=" * 60)

    input = torch.randn(4, 3, requires_grad=True)
    weight = torch.randn(2, 3, requires_grad=True)
    bias = torch.randn(2, requires_grad=True)

    output = LinearFunction.apply(input, weight, bias)
    print(f"输入: {input.shape}")
    print(f"权重: {weight.shape}")
    print(f"输出: {output.shape}")

    loss = output.sum()
    loss.backward()

    print(f"\ninput.grad: {input.grad.shape}")
    print(f"weight.grad: {weight.grad.shape}")
    print(f"bias.grad: {bias.grad.shape}")

    print("\n--- 与 nn.Linear 对比 ---")
    linear = nn.Linear(3, 2)
    linear.weight = nn.Parameter(weight.clone().detach())
    linear.bias = nn.Parameter(bias.clone().detach())
    out_ref = linear(input.clone().detach())
    print(f"nn.Linear 输出与自定义一致: {torch.allclose(output.detach(), out_ref, atol=1e-6)}")
    print()


def demo_gradient_reversal():
    print("=" * 60)
    print("4. 梯度反转层 (DANN 域适应)")
    print("=" * 60)

    x = torch.randn(3, requires_grad=True)
    lambda_ = 1.0

    y = GradientReversal.apply(x, lambda_)
    print(f"前向: 输入={x.data}, 输出={y.data} (相同)")

    loss = y.sum()
    loss.backward()
    print(f"反向: 梯度={x.grad} (反转!)")
    print(f"理论值: -{lambda_} * ones = {-lambda_}")
    print()


def demo_ctx_save_for_backward():
    print("=" * 60)
    print("5. ctx.save_for_backward 机制详解")
    print("=" * 60)

    class SaveDemo(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            ctx.constant = 42
            return x * 2

        @staticmethod
        def backward(ctx, grad_output):
            x, = ctx.saved_tensors
            print(f"  saved tensor: shape={x.shape}")
            print(f"  ctx.constant: {ctx.constant}")
            return grad_output * 2

    x = torch.randn(3, requires_grad=True)
    y = SaveDemo.apply(x)
    y.sum().backward()

    print("\n--- 为什么必须用 save_for_backward ---")
    print("1. 内存管理: backward 后自动释放 saved tensors")
    print("2. 版本追踪: 检测 in-place 修改")
    print("3. Double backward 支持")
    print("4. 只能保存 Tensor, 其他数据用 ctx.attr")
    print()


if __name__ == "__main__":
    demo_custom_relu()
    demo_custom_sigmoid()
    demo_custom_linear()
    demo_gradient_reversal()
    demo_ctx_save_for_backward()
