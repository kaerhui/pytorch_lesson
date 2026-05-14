import torch
import torch.nn as nn
import torch.nn.functional as F


def demo_cross_entropy():
    print("=" * 60)
    print("1. CrossEntropyLoss 详解")
    print("=" * 60)

    criterion = nn.CrossEntropyLoss()

    logits = torch.tensor([[2.0, 1.0, 0.1],
                           [0.5, 2.5, 0.3]])
    targets = torch.tensor([0, 1])
    loss = criterion(logits, targets)
    print(f"Logits:\n{logits}")
    print(f"Targets: {targets}")
    print(f"CrossEntropyLoss: {loss.item():.4f}")

    print("\n--- 手动计算验证: LogSoftmax + NLLLoss ---")
    log_softmax = F.log_softmax(logits, dim=1)
    print(f"LogSoftmax:\n{log_softmax}")
    nll_loss = F.nll_loss(log_softmax, targets)
    print(f"NLLLoss: {nll_loss.item():.4f}")
    print(f"与 CrossEntropyLoss 一致: {torch.isclose(loss, nll_loss)}")

    print("\n--- label_smoothing ---")
    criterion_smooth = nn.CrossEntropyLoss(label_smoothing=0.1)
    loss_smooth = criterion_smooth(logits, targets)
    print(f"CrossEntropyLoss(label_smoothing=0.1): {loss_smooth.item():.4f}")

    print("\n--- class_weight ---")
    weights = torch.tensor([1.0, 2.0, 3.0])
    criterion_weighted = nn.CrossEntropyLoss(weight=weights)
    loss_weighted = criterion_weighted(logits, targets)
    print(f"CrossEntropyLoss(weight=[1,2,3]): {loss_weighted.item():.4f}")
    print()


def demo_bce_with_logits():
    print("=" * 60)
    print("2. BCEWithLogitsLoss 详解")
    print("=" * 60)

    criterion = nn.BCEWithLogitsLoss()

    logits = torch.tensor([1.5, -0.5, 2.0, -1.0])
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0])
    loss = criterion(logits, targets)
    print(f"Logits: {logits}")
    print(f"Targets: {targets}")
    print(f"BCEWithLogitsLoss: {loss.item():.4f}")

    print("\n--- 手动计算: Sigmoid + BCELoss ---")
    probs = torch.sigmoid(logits)
    print(f"Sigmoid probs: {probs}")
    bce_manual = F.binary_cross_entropy(probs, targets)
    print(f"手动 BCE: {bce_manual.item():.4f}")
    print(f"与 BCEWithLogitsLoss 一致: {torch.isclose(loss, bce_manual)}")

    print("\n--- 数值稳定性对比 ---")
    extreme_logits = torch.tensor([100.0, -100.0])
    extreme_targets = torch.tensor([1.0, 0.0])

    loss_stable = nn.BCEWithLogitsLoss()(extreme_logits, extreme_targets)
    print(f"BCEWithLogitsLoss (极端值): {loss_stable.item():.4f}")

    probs_extreme = torch.sigmoid(extreme_logits)
    loss_unstable = F.binary_cross_entropy(probs_extreme, extreme_targets)
    print(f"Sigmoid+BCELoss (极端值): {loss_unstable.item():.4f}")
    print("BCEWithLogitsLoss 内部用 log-sum-exp 技巧更稳定")
    print()


def demo_other_losses():
    print("=" * 60)
    print("3. 其他常用损失函数")
    print("=" * 60)

    pred = torch.randn(4, 10)
    target_class = torch.randint(0, 10, (4,))
    target_reg = torch.randn(4, 1)

    mse = nn.MSELoss()(torch.randn(4, 1), target_reg)
    print(f"MSELoss: {mse.item():.4f}")

    l1 = nn.L1Loss()(torch.randn(4, 1), target_reg)
    print(f"L1Loss: {l1.item():.4f}")

    smooth_l1 = nn.SmoothL1Loss()(torch.randn(4, 1), target_reg)
    print(f"SmoothL1Loss: {smooth_l1.item():.4f}")

    nll = nn.NLLLoss()(F.log_softmax(pred, dim=1), target_class)
    print(f"NLLLoss: {nll.item():.4f}")

    print("\n--- SmoothL1 vs L1 vs L2 可视化 ---")
    diff = torch.linspace(-3, 3, 100)
    l1_val = diff.abs()
    l2_val = diff ** 2
    smooth_l1_val = torch.where(diff.abs() < 1, 0.5 * diff ** 2, diff.abs() - 0.5)
    print(f"diff=0.5: L1={0.5:.2f}, L2={0.25:.2f}, SmoothL1={0.125:.2f}")
    print(f"diff=2.0: L1={2.0:.2f}, L2={4.0:.2f}, SmoothL1={1.5:.2f}")
    print("SmoothL1 在小误差时用L2(平滑), 大误差时用L1(抗异常值)")
    print()


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.exp(-bce)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits, targets):
        n_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        smooth_targets = torch.full_like(log_probs, self.smoothing / n_classes)
        smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing + self.smoothing / n_classes)
        loss = (-smooth_targets * log_probs).sum(dim=-1).mean()
        return loss


def demo_custom_losses():
    print("=" * 60)
    print("4. 自定义损失函数")
    print("=" * 60)

    logits = torch.randn(8)
    targets = torch.tensor([1., 0., 1., 0., 1., 0., 1., 0.])

    focal = FocalLoss(alpha=0.25, gamma=2.0)
    loss_focal = focal(logits, targets)
    print(f"FocalLoss: {loss_focal.item():.4f}")

    bce = F.binary_cross_entropy_with_logits(logits, targets)
    print(f"BCEWithLogitsLoss: {bce.item():.4f}")

    print("\n--- FocalLoss 优势: 对易分样本降权 ---")
    easy_logits = torch.tensor([5.0, -5.0, 5.0, -5.0])
    easy_targets = torch.tensor([1., 0., 1., 0.])
    hard_logits = torch.tensor([0.1, -0.1, 0.1, -0.1])
    hard_targets = torch.tensor([1., 0., 1., 0.])

    focal_easy = FocalLoss()(easy_logits, easy_targets)
    focal_hard = FocalLoss()(hard_logits, hard_targets)
    print(f"易分样本 FocalLoss: {focal_easy.item():.4f}")
    print(f"难分样本 FocalLoss: {focal_hard.item():.4f}")
    print(f"难/易比值: {focal_hard.item()/focal_easy.item():.2f}x (Focal 放大了难样本权重)")

    print("\n--- LabelSmoothingCrossEntropy ---")
    logits_cls = torch.randn(4, 10)
    targets_cls = torch.randint(0, 10, (4,))

    ce = nn.CrossEntropyLoss()(logits_cls, targets_cls)
    ls_ce = LabelSmoothingCrossEntropy(smoothing=0.1)(logits_cls, targets_cls)
    print(f"标准 CrossEntropy: {ce.item():.4f}")
    print(f"Label Smoothing CE: {ls_ce.item():.4f}")
    print()


if __name__ == "__main__":
    demo_cross_entropy()
    demo_bce_with_logits()
    demo_other_losses()
    demo_custom_losses()
