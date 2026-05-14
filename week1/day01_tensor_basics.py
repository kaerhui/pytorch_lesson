import torch


def demo_tensor_storage():
    print("=" * 60)
    print("1. Tensor 存储模型：Storage + Stride + Layout")
    print("=" * 60)

    a = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    print(f"Tensor:\n{a}")
    print(f"Shape: {a.shape}")
    print(f"Stride: {a.stride()}")
    print(f"Storage offset: {a.storage_offset()}")
    print(f"Storage data: {a.storage()[:]}")
    print(f"Layout: {a.layout}")
    print()

    print("--- 通过 stride 理解索引 ---")
    print(f"a[1, 2] = {a[1, 2]}")
    offset = 1 * a.stride()[0] + 2 * a.stride()[1]
    print(f"storage[{offset}] = {a.storage()[offset]}")
    print()


def demo_contiguous():
    print("=" * 60)
    print("2. Contiguous vs 非Contiguous")
    print("=" * 60)

    a = torch.arange(12).reshape(3, 4)
    print(f"原始 Tensor:\n{a}")
    print(f"is_contiguous: {a.is_contiguous()}, stride: {a.stride()}")

    b = a.t()
    print(f"\n转置后:\n{b}")
    print(f"is_contiguous: {b.is_contiguous()}, stride: {b.stride()}")

    try:
        c = b.view(4, 3)
    except RuntimeError as e:
        print(f"view 报错: {e}")

    c = b.reshape(4, 3)
    print(f"\nreshape 成功:\n{c}")
    print(f"is_contiguous: {c.is_contiguous()}")

    d = b.contiguous()
    print(f"\ncontiguous 后:\n{d}")
    print(f"is_contiguous: {d.is_contiguous()}, stride: {d.stride()}")
    print()


def demo_view_vs_reshape():
    print("=" * 60)
    print("3. view vs reshape 区别")
    print("=" * 60)

    a = torch.arange(12)

    v = a.view(3, 4)
    r = a.reshape(3, 4)
    print(f"view 结果与原 Tensor 共享存储: {v.storage().data_ptr() == a.storage().data_ptr()}")
    print(f"reshape 结果与原 Tensor 共享存储: {r.storage().data_ptr() == a.storage().data_ptr()}")

    a[0] = 999
    print(f"\n修改 a[0] 后:")
    print(f"view: {v[0, 0].item()} (同步变化)")
    print(f"reshape: {r[0, 0].item()} (同步变化)")

    b = torch.arange(12).reshape(3, 4).t()
    print(f"\n非连续 Tensor (转置后):")
    print(f"view 会报错, reshape 会自动 contiguous")
    r2 = b.reshape(-1)
    print(f"reshape 成功, is_contiguous: {r2.is_contiguous()}")
    print()


def demo_device_management():
    print("=" * 60)
    print("4. Device 管理")
    print("=" * 60)

    t_cpu = torch.tensor([1.0, 2.0, 3.0])
    print(f"创建在 CPU: device={t_cpu.device}")

    if torch.cuda.is_available():
        t_cuda = t_cpu.to('cuda')
        print(f"转移到 CUDA: device={t_cuda.device}")

        t_back = t_cuda.cpu()
        print(f"转回 CPU: device={t_back.device}")

        print(f"CUDA 设备数量: {torch.cuda.device_count()}")
        print(f"当前 CUDA 设备: {torch.cuda.current_device()}")
        print(f"设备名称: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA 不可用，跳过 GPU 相关演示")
    print()


def demo_dynamic_graph():
    print("=" * 60)
    print("5. 动态计算图执行逻辑")
    print("=" * 60)

    x = torch.tensor([2.0], requires_grad=True)
    y = x ** 2
    z = 3 * y + 1

    print(f"x = {x.item()}")
    print(f"y = x^2 = {y.item()}")
    print(f"z = 3y + 1 = {z.item()}")
    print(f"z.grad_fn: {z.grad_fn}")
    print(f"y.grad_fn: {y.grad_fn}")

    z.backward()
    print(f"\n反向传播后 x.grad = {x.grad.item()}")
    print(f"理论值: dz/dx = 3 * 2x = 3 * 2 * 2 = 12")

    print("\n--- 动态图特性：每次前向构建新图 ---")
    x2 = torch.tensor([3.0], requires_grad=True)
    if x2 > 0:
        y2 = x2 * 2
    else:
        y2 = x2 * 3
    y2.backward()
    print(f"x=3 > 0, 走 y=2x 分支, grad = {x2.grad.item()}")
    print()


def demo_dtype_and_casting():
    print("=" * 60)
    print("6. 数据类型与类型转换")
    print("=" * 60)

    t = torch.tensor([1.5, 2.7, 3.9])
    print(f"默认 dtype: {t.dtype}")

    t16 = t.half()
    print(f"float16: {t16.dtype}, 值: {t16}")

    t64 = t.double()
    print(f"float64: {t64.dtype}, 值: {t64}")

    t_int = t.int()
    print(f"int32: {t_int.dtype}, 值: {t_int} (截断小数)")

    t_bf16 = t.bfloat16()
    print(f"bfloat16: {t_bf16.dtype}, 值: {t_bf16}")
    print()


if __name__ == "__main__":
    demo_tensor_storage()
    demo_contiguous()
    demo_view_vs_reshape()
    demo_device_management()
    demo_dynamic_graph()
    demo_dtype_and_casting()
