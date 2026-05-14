import torch
import torch.nn as nn


def demo_grad_fn_chain():
    print("=" * 60)
    print("1. Tensor 的 grad_fn 链")
    print("=" * 60)

    x = torch.tensor([2.0], requires_grad=True)
    w = torch.tensor([3.0], requires_grad=True)
    b = torch.tensor([1.0], requires_grad=True)

    y = x * w + b
    z = y ** 2

    print(f"z = (x*w + b)^2")
    print(f"z.grad_fn: {z.grad_fn}")
    print(f"z.grad_fn.next_functions: {z.grad_fn.next_functions}")

    for i, (fn, idx) in enumerate(z.grad_fn.next_functions):
        print(f"  [{i}] {fn}, output_idx={idx}")
        if fn is not None and hasattr(fn, 'next_functions'):
            for j, (fn2, idx2) in enumerate(fn.next_functions):
                print(f"      [{j}] {fn2}, output_idx={idx2}")

    z.backward()
    print(f"\nx.grad = {x.grad} (理论值: 2*(x*w+b)*w = 2*7*3 = 42)")
    print(f"w.grad = {w.grad} (理论值: 2*(x*w+b)*x = 2*7*2 = 28)")
    print(f"b.grad = {b.grad} (理论值: 2*(x*w+b)*1 = 2*7 = 14)")
    print()


def demo_leaf_vs_nonleaf():
    print("=" * 60)
    print("2. 叶子节点与非叶子节点")
    print("=" * 60)

    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    print(f"x.is_leaf: {x.is_leaf}, requires_grad: {x.requires_grad}")

    y = x * 2
    print(f"y.is_leaf: {y.is_leaf}, requires_grad: {y.requires_grad}, grad_fn: {y.grad_fn}")

    z = y.sum()
    z.backward()

    print(f"x.grad: {x.grad} (叶子节点保存梯度)")
    print(f"y.grad: {y.grad} (非叶子节点默认不保存)")

    print("\n--- retain_grad 保留非叶子梯度 ---")
    x2 = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y2 = x2 * 2
    y2.retain_grad()
    z2 = y2.sum()
    z2.backward()
    print(f"y2.grad (retain_grad): {y2.grad}")
    print()


def demo_backward_details():
    print("=" * 60)
    print("3. backward() 参数详解")
    print("=" * 60)

    print("--- retain_graph ---")
    x = torch.tensor([2.0], requires_grad=True)
    y = x ** 3
    y.backward(retain_graph=True)
    print(f"第一次 backward: x.grad = {x.grad}")

    y.backward()
    print(f"第二次 backward (梯度累加): x.grad = {x.grad}")

    print("\n--- gradient 参数 (非标量输出) ---")
    x2 = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y2 = x2 ** 2
    grad_weights = torch.tensor([0.1, 0.2, 0.3])
    y2.backward(grad_weights)
    print(f"y = x^2, gradient=[0.1,0.2,0.3]")
    print(f"x.grad = {x2.grad}")
    print(f"理论值: 2*x*gradient = {2 * torch.tensor([1.,2.,3.]) * grad_weights}")
    print()


def demo_computation_graph_lifecycle():
    print("=" * 60)
    print("4. 计算图生命周期")
    print("=" * 60)

    print("--- 默认: backward 后释放图 ---")
    x = torch.tensor([2.0], requires_grad=True)
    y = x * 3
    z = y ** 2
    z.backward()
    print(f"backward 后 z.grad_fn: {z.grad_fn}")
    print(f"backward 后 y.grad_fn: {y.grad_fn}")

    try:
        z.backward()
    except RuntimeError as e:
        print(f"再次 backward 报错: {e}")

    print("\n--- retain_graph=True 保留图 ---")
    x2 = torch.tensor([2.0], requires_grad=True)
    y2 = x2 * 3
    z2 = y2 ** 2
    z2.backward(retain_graph=True)
    print(f"第一次 backward 成功")
    z2.backward()
    print(f"第二次 backward 也成功")
    print()


def demo_detach_and_no_grad():
    print("=" * 60)
    print("5. detach() 与 torch.no_grad()")
    print("=" * 60)

    x = torch.tensor([2.0], requires_grad=True)
    y = x ** 2

    print("--- detach(): 从计算图分离 ---")
    y_detached = y.detach()
    print(f"y.requires_grad: {y.requires_grad}")
    print(f"y_detached.requires_grad: {y_detached.requires_grad}")
    print(f"y_detached.grad_fn: {y_detached.grad_fn}")

    print("\n--- torch.no_grad(): 上下文管理器 ---")
    with torch.no_grad():
        z = x ** 3
        print(f"no_grad 内 z.requires_grad: {z.requires_grad}")

    z2 = x ** 3
    print(f"no_grad 外 z2.requires_grad: {z2.requires_grad}")

    print("\n--- @torch.no_grad() 装饰器 ---")
    @torch.no_grad()
    def inference(model, x):
        return model(x)

    model = nn.Linear(5, 2)
    inp = torch.randn(3, 5)
    out = inference(model, inp)
    print(f"推理输出 requires_grad: {out.requires_grad}")
    print()


def demo_inplace_operations():
    print("=" * 60)
    print("6. In-place 操作与计算图安全")
    print("=" * 60)

    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = x * 2

    try:
        y += 1
    except RuntimeError as e:
        print(f"In-place 修改报错: {e}")

    print("\n--- 安全的替代方案 ---")
    x2 = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y2 = x2 * 2
    y2 = y2 + 1  # 非 in-place
    print(f"非 in-place 操作: 成功, requires_grad={y2.requires_grad}")

    print("\n--- In-place 操作的风险 ---")
    print("1. 覆盖 grad_fn 需要的中间值")
    print("2. 导致 backward 计算错误")
    print("3. 版本计数器不匹配")
    print()


if __name__ == "__main__":
    demo_grad_fn_chain()
    demo_leaf_vs_nonleaf()
    demo_backward_details()
    demo_computation_graph_lifecycle()
    demo_detach_and_no_grad()
    demo_inplace_operations()
