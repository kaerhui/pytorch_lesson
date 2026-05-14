# Day 7：全量知识点模拟面试

---

## 一、基础知识 (30题)

### 1.1 Tensor 与 Autograd

**Q1: PyTorch Tensor 的存储机制是什么？**

```
A: Tensor 由 Storage + Size + Stride + Offset 组成:
- Storage: 一维连续内存，存储实际数据
- Size: 各维度大小
- Stride: 每个维度上移动到下一个元素需要跳过多少个存储位置
- Offset: 起始偏移量

关键概念:
- contiguous: stride[i] == stride[i+1] * size[i+1]
- view vs reshape: view要求contiguous，reshape不要求(必要时拷贝)
- transpose/permute 后通常不 contiguous，需要 contiguous() 才能view
```

**Q2: autograd 的计算图是如何构建和执行的？**

```
A:
构建阶段(前向传播):
- 每个Tensor操作创建一个Function节点
- 节点记录输入Tensor和操作类型
- 输出Tensor的grad_fn指向该节点
- 形成DAG(有向无环图)

执行阶段(反向传播):
- 从loss开始，按拓扑逆序遍历
- 每个节点调用backward()计算梯度
- 梯度沿DAG传递到叶子节点
- 非叶子节点的梯度默认释放(retain_graph可保留)

关键:
- 叶子节点: requires_grad=True且由用户创建的Tensor
- grad_fn: 非叶子节点的梯度函数
- is_leaf: 判断是否为叶子节点
```

**Q3: 梯度消失和梯度爆炸的原因和解决方案？**

```
原因:
- 梯度消失: 反向传播中，梯度连乘<1的值 → 指数衰减
- 梯度爆炸: 梯度连乘>1的值 → 指数增长

解决方案:
| 方案 | 梯度消失 | 梯度爆炸 |
|------|---------|---------|
| 权重初始化 (Xavier/He) | ✅ | ✅ |
| BatchNorm/LayerNorm | ✅ | ✅ |
| 残差连接 (ResNet) | ✅ | - |
| 梯度裁剪 | - | ✅ |
| LSTM/GRU 门控 | ✅ | - |
| 合适的激活函数 (ReLU) | ✅ | - |
| 梯度钩子监控 | 诊断 | 诊断 |
```

---

### 1.2 模型与训练

**Q4: nn.Module 的 __setattr__ 机制？**

```
A: nn.Module重写了__setattr__，拦截属性赋值:
- nn.Parameter → 存入 _parameters 字典
- nn.Module → 存入 _modules 字典
- Tensor + register_buffer → 存入 _buffers 字典
- 其他 → 存入 __dict__

这意味着:
  self.weight = nn.Parameter(...)  → _parameters['weight']
  self.layer = nn.Linear(...)      → _modules['layer']
  self.running_mean = ...          → 需要register_buffer
  self.my_value = 42               → __dict__['my_value']

parameters() 递归遍历 _parameters 和 _modules
state_dict() 包含 _parameters 和 _buffers
```

**Q5: Dropout 在训练和推理时的行为差异？**

```
训练时:
- 随机将部分神经元置零
- 概率为 p (如0.5)
- 剩余神经元乘以 1/(1-p) (inverted dropout)
- 起正则化作用，防止过拟合

推理时:
- 不丢弃任何神经元
- 不需要缩放 (训练时已做inverted dropout)
- model.eval() 切换行为

实现原理:
- torch.nn.functional.dropout(x, p, training)
- training=True: 随机mask + 缩放
- training=False: 直接返回x
```

**Q6: BatchNorm vs LayerNorm vs GroupNorm？**

```
| 特性 | BatchNorm | LayerNorm | GroupNorm |
|------|-----------|-----------|-----------|
| 归一化维度 | (N, H, W) | (C, H, W) | (C/G, H, W) |
| 依赖batch | 是 | 否 | 否 |
| 运行统计 | running_mean/var | 无 | 无 |
| 适用 | CNN | NLP/Transformer | 通用 |
| 小batch | 不稳定 | 稳定 | 稳定 |
| 分布式 | 需SyncBN | 天然支持 | 天然支持 |

BatchNorm: 沿batch维度归一化，每个channel独立统计
LayerNorm: 沿feature维度归一化，每个样本独立统计
GroupNorm: 分组归一化，每组内沿feature维度统计
```

---

## 二、进阶知识 (20题)

### 2.1 分布式与优化

**Q7: DDP 的梯度同步过程？**

```
1. 前向传播: DDP在每个参数上注册autograd_hook
2. 反向传播:
   a. 某参数梯度计算完成 → 触发hook
   b. 梯度放入对应桶(bucket)
   c. 桶满 → 启动异步all-reduce
   d. all-reduce与后续层反向计算重叠
3. 所有桶all-reduce完成
4. 梯度除以world_size(平均)
5. optimizer.step()使用同步后梯度

关键优化:
- 梯度分桶: 减少通信次数，实现通信计算重叠
- 逆序分桶: 与反向传播顺序匹配
- 异步通信: 不阻塞反向计算
```

**Q8: 混合精度训练中GradScaler的工作原理？**

```
问题: FP16最小正数≈5.96e-8，小梯度会下溢为0

解决方案:
1. 将loss乘以缩放因子S (如65536)
2. 梯度也被放大S倍 → 不再下溢
3. 更新前将梯度除以S → 恢复原始大小

动态调整:
- 无inf/nan: scale *= growth_factor (×2)，每growth_interval步
- 有inf/nan: scale *= backoff_factor (×0.5)，跳过本次更新
- 平衡点: scale足够大避免下溢，但不至于频繁溢出

代码:
  scaler.scale(loss).backward()    # 放大loss
  scaler.unscale_(optimizer)        # 梯度除以scale
  scaler.step(optimizer)            # 检查inf/nan，更新参数
  scaler.update()                   # 调整scale
```

**Q9: 量化的三种方式对比？**

```
| 方式 | 动态量化 | 静态量化 | QAT |
|------|---------|---------|-----|
| 权重 | 预先INT8 | 预先INT8 | 假量化训练后INT8 |
| 激活 | 推理时动态量化 | 预先INT8(校准) | 假量化训练后INT8 |
| 需要数据 | 否 | 是(校准) | 是(训练) |
| 精度损失 | 最小 | 中等 | 最小 |
| 实现难度 | 最简单 | 中等 | 最复杂 |
| 适用 | NLP/RNN | CNN推理 | 精度敏感 |

量化公式: q = round(x/scale + zero_point)
对称量化: zero_point=0, scale=max(|x|)/127
非对称量化: scale=(max-min)/255, zero_point=round(-min/scale)
```

---

### 2.2 部署与工程

**Q10: TorchScript trace 和 script 的区别？**

```
trace:
- 记录example_input经过模型时的实际运算路径
- 不支持控制流(if/else, for/while)
- 简单，兼容性好
- 适合无控制流的模型(CNN等)

script:
- 分析Python源代码，生成静态图
- 支持控制流
- 部分Python语法不支持
- 适合有控制流的模型(RNN, 条件逻辑)

混合使用:
- 子模块用trace (无控制流)
- 整体用script (有控制流)
- @torch.jit.ignore 跳过不支持的方法
```

**Q11: ONNX导出常见问题？**

```
1. 不支持的算子
   → 注册symbolic函数或用基本算子替代

2. 动态形状
   → 设置dynamic_axes参数
   → 避免运行时计算的reshape

3. 自定义层
   → 实现symbolic方法映射到ONNX算子

4. 版本兼容
   → 选择合适的opset_version
   → 推荐opset_version=14

5. 验证一致性
   → onnx.checker.check_model()
   → 对比PyTorch和ONNX Runtime输出
   → rtol=1e-3, atol=1e-5
```

---

## 三、综合场景题 (10题)

**Q12: 设计一个实时视频分析服务**

```
架构:
  视频流 → 帧提取 → 预处理 → 模型推理 → 后处理 → 结果输出

关键技术:
1. 帧提取: OpenCV/GStreamer, 30fps → 每帧33ms预算
2. 预处理: Resize + Normalize, GPU上执行(CUDA预处理)
3. 推理: TensorRT FP16, batch=1, 延迟<10ms
4. 后处理: NMS + 业务逻辑, CPU执行
5. 服务: FastAPI + 消息队列, 异步处理

优化:
- 跳帧: 每2-3帧推理一次，中间帧用光流/跟踪
- 动态batch: 累积帧后批量推理
- 模型: YOLOv8n (小快) vs YOLOv8x (准慢)
- 量化: INT8量化，延迟降低2-3x
```

**Q13: 训练OOM怎么办？**

```
诊断:
1. nvidia-smi 查看显存占用
2. torch.cuda.memory_summary() 详细分析
3. 梯度钩子监控各层激活值大小

解决方案 (按优先级):
1. 减小batch_size + 梯度累加
2. 混合精度训练 (节省~50%显存)
3. gradient checkpointing (用计算换显存)
4. 优化数据加载 (pin_memory, 预取)
5. 模型并行 (大模型)
6. CPU offload (ZeRO-Offload)

gradient checkpointing:
- 只保存部分层的激活值
- 反向传播时重新计算丢弃的激活值
- 显存: O(N) → O(√N)
- 训练时间: 增加~30%
```

**Q14: 模型精度不如预期怎么排查？**

```
排查步骤:
1. 过拟合检查
   - 训练loss vs 验证loss
   - 如果训练loss很低但验证loss高 → 过拟合
   - 解决: 正则化、Dropout、数据增强、早停

2. 欠拟合检查
   - 训练loss也高 → 欠拟合
   - 解决: 增大模型、调学习率、更多epoch

3. 学习率问题
   - loss震荡 → lr太大
   - loss下降慢 → lr太小
   - 使用LR Finder确定合适范围

4. 数据问题
   - 标签错误 → 人工检查
   - 类别不均衡 → 重采样/Focal Loss
   - 数据量不足 → 数据增强/迁移学习

5. 梯度问题
   - 梯度消失/爆炸 → 梯度钩子监控
   - 梯度异常 → 检查损失函数和标签
```

---

## 四、代码手写题 (5题)

**Q15: 手写Self-Attention**

```python
class SelfAttention(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = self.proj(x)
        return x
```

**Q16: 手写Focal Loss**

```python
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss
```

**Q17: 手写梯度累加训练循环**

```python
def train_with_accumulation(model, loader, optimizer, criterion, accum_steps=4):
    model.train()
    optimizer.zero_grad()

    for i, (data, target) in enumerate(loader):
        output = model(data)
        loss = criterion(output, target) / accum_steps
        loss.backward()

        if (i + 1) % accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
```

---

## 五、面试心态与策略

### 5.1 回答策略

```
1. 听清问题 → 确认理解 (可以复述问题)
2. 先给结论 → 再展开细节
3. 不确定时 → 说出已知部分 + 推理过程
4. 不会时 → 诚实说不会 + 相关知识
5. 主动引导 → 聊自己擅长的领域
```

### 5.2 反问环节

```
好的反问:
1. 团队目前的技术栈是什么？
2. 这个岗位最大的技术挑战是什么？
3. 团队如何做技术选型和决策？
4. 有没有技术分享和成长的机会？

避免的反问:
1. 加班多吗？(太直接)
2. 能不能远程？(面试阶段不合适)
3. 我表现怎么样？(给面试官压力)
```

---

## 本日关键词

`模拟面试`, `Tensor存储`, `autograd计算图`, `梯度消失/爆炸`, `nn.Module`, `Dropout`, `BatchNorm`, `DDP梯度同步`, `GradScaler`, `量化对比`, `TorchScript`, `ONNX导出`, `OOM排查`, `精度排查`, `Self-Attention`, `FocalLoss`, `梯度累加`, `面试策略`
