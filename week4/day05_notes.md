# Day 5：数据闭环全流程

---

## 一、数据闭环概述

### 1.1 什么是数据闭环

```
数据闭环 (Data Flywheel):
  模型部署 → 发现问题 → 收集数据 → 标注 → 训练 → 更新模型 → 部署
       ↑                                                          │
       └──────────────────────────────────────────────────────────┘

核心思想: 模型越用越好，数据越用越准
```

### 1.2 数据闭环的关键环节

```
1. 在线推理 → 收集预测结果
2. 难例挖掘 → 发现模型薄弱样本
3. 主动学习 → 选择最有价值的样本标注
4. 数据标注 → 人工/半自动标注
5. 数据质量检查 → 清洗和验证
6. 模型重训练 → 用新数据训练
7. A/B 测试 → 验证新模型效果
8. 模型上线 → 替换旧模型
```

---

## 二、难例挖掘 (Hard Example Mining)

### 2.1 基于置信度的难例

```python
class ConfidenceBasedMiner:
    def __init__(self, threshold=0.5):
        self.threshold = threshold

    def mine(self, predictions, images):
        hard_examples = []
        for pred, img in zip(predictions, images):
            max_conf = pred['scores'].max()
            if max_conf < self.threshold:
                hard_examples.append({
                    'image': img,
                    'confidence': float(max_conf),
                    'reason': 'low_confidence',
                })
        return hard_examples
```

### 2.2 基于不确定性的难例

```python
class UncertaintyMiner:
    def __init__(self, num_mc_samples=10):
        self.num_mc_samples = num_mc_samples

    def mine(self, model, images):
        model.train()  # 启用 Dropout (MC Dropout)
        all_predictions = []

        with torch.no_grad():
            for _ in range(self.num_mc_samples):
                preds = model(images)
                all_predictions.append(preds)

        # 计算预测方差 (不确定性)
        stacked = torch.stack(all_predictions)
        variance = stacked.var(dim=0)

        # 方差大的样本 = 难例
        high_uncertainty = variance.mean(dim=-1) > 0.1
        return high_uncertainty.nonzero().squeeze().tolist()
```

### 2.3 基于损失的难例

```python
class LossBasedMiner:
    def __init__(self, percentile=90):
        self.percentile = percentile

    def mine(self, model, dataloader, criterion):
        sample_losses = []

        with torch.no_grad():
            for data, target in dataloader:
                output = model(data)
                loss = criterion(output, target, reduction='none')
                sample_losses.extend(loss.tolist())

        threshold = np.percentile(sample_losses, self.percentile)
        hard_indices = [i for i, l in enumerate(sample_losses) if l > threshold]
        return hard_indices
```

---

## 三、主动学习 (Active Learning)

### 3.1 主动学习策略

| 策略 | 原理 | 适用场景 |
|------|------|----------|
| 不确定性采样 | 选择模型最不确定的样本 | 分类任务 |
| 多样性采样 | 选择特征空间中分散的样本 | 覆盖度 |
| 混合采样 | 不确定性 + 多样性 | 通用 |
| 委员会查询 | 多模型投票不一致的样本 | 集成模型 |

### 3.2 不确定性采样实现

```python
class UncertaintySampler:
    def __init__(self, strategy='entropy'):
        self.strategy = strategy

    def compute_uncertainty(self, probs):
        if self.strategy == 'entropy':
            return -(probs * torch.log(probs + 1e-8)).sum(dim=-1)
        elif self.strategy == 'margin':
            sorted_probs, _ = probs.sort(dim=-1, descending=True)
            return sorted_probs[:, 0] - sorted_probs[:, 1]
        elif self.strategy == 'least_confident':
            return 1 - probs.max(dim=-1)[0]

    def select(self, unlabeled_pool, model, budget=100):
        model.eval()
        all_uncertainties = []

        with torch.no_grad():
            for data in unlabeled_pool:
                probs = torch.softmax(model(data), dim=-1)
                uncertainty = self.compute_uncertainty(probs)
                all_uncertainties.append(uncertainty)

        all_uncertainties = torch.cat(all_uncertainties)
        _, top_indices = all_uncertainties.topk(budget)
        return top_indices.tolist()
```

### 3.3 多样性采样

```python
class DiversitySampler:
    def __init__(self, feature_dim=512):
        self.feature_dim = feature_dim

    def select(self, features, budget=100, labeled_features=None):
        """
        features: (N, D) 未标注样本特征
        labeled_features: (M, D) 已标注样本特征
        """
        selected = []

        if labeled_features is not None:
            # 初始: 选择离已标注样本最远的
            dist = torch.cdist(features, labeled_features)
            min_dist = dist.min(dim=1)[0]
            first = min_dist.argmax().item()
        else:
            first = torch.randint(len(features), (1,)).item()

        selected.append(first)

        for _ in range(budget - 1):
            # 选择离已选样本最远的
            selected_features = features[selected]
            dist = torch.cdist(features, selected_features)
            min_dist = dist.min(dim=1)[0]

            for s in selected:
                min_dist[s] = -1  # 排除已选

            next_idx = min_dist.argmax().item()
            selected.append(next_idx)

        return selected
```

---

## 四、数据质量检查

### 4.1 常见数据质量问题

| 问题 | 检测方法 | 处理方式 |
|------|----------|----------|
| 标签错误 | 交叉验证、模型预测 | 人工复核 |
| 标签不一致 | 标注者一致性 (Kappa) | 重新标注 |
| 重复数据 | 哈希/特征去重 | 删除 |
| 数据偏斜 | 类别分布统计 | 重采样 |
| 噪声数据 | 离群点检测 | 清洗 |
| 隐私数据 | 正则匹配 | 脱敏 |

### 4.2 标签噪声检测

```python
class LabelNoiseDetector:
    def __init__(self, model, n_folds=5):
        self.model = model
        self.n_folds = n_folds

    def detect(self, dataset, threshold=0.3):
        suspicious = []

        from sklearn.model_selection import KFold
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=42)

        for train_idx, val_idx in kf.split(dataset):
            # 训练
            train_subset = torch.utils.data.Subset(dataset, train_idx)
            val_subset = torch.utils.data.Subset(dataset, val_idx)

            # 在训练集上训练模型
            self._train(train_subset)

            # 在验证集上检查标签
            for idx in val_idx:
                data, label = dataset[idx]
                pred = self.model(data.unsqueeze(0)).argmax(dim=1).item()
                if pred != label:
                    suspicious.append(idx)

        # 多次被标记的样本更可能是噪声
        from collections import Counter
        counts = Counter(suspicious)
        noisy_indices = [idx for idx, cnt in counts.items() if cnt / self.n_folds > threshold]
        return noisy_indices
```

### 4.3 数据去重

```python
class DataDeduplicator:
    def __init__(self, method='hash'):
        self.method = method

    def deduplicate(self, dataset):
        if self.method == 'hash':
            return self._hash_dedup(dataset)
        elif self.method == 'feature':
            return self._feature_dedup(dataset)

    def _hash_dedup(self, dataset):
        seen = set()
        unique_indices = []
        for i in range(len(dataset)):
            data, _ = dataset[i]
            h = hash(data.tobytes())
            if h not in seen:
                seen.add(h)
                unique_indices.append(i)
        return unique_indices

    def _feature_dedup(self, dataset, threshold=0.99):
        features = []
        for i in range(len(dataset)):
            data, _ = dataset[i]
            features.append(data.flatten())

        features = torch.stack(features)
        sim = torch.mm(features, features.T) / (
            features.norm(dim=1, keepdim=True) * features.norm(dim=1, keepdim=True).T
        )

        unique_indices = []
        removed = set()
        for i in range(len(dataset)):
            if i in removed:
                continue
            unique_indices.append(i)
            similar = (sim[i] > threshold).nonzero().squeeze().tolist()
            for j in similar:
                if j > i:
                    removed.add(j)
        return unique_indices
```

---

## 五、自动化数据管线

### 5.1 数据版本管理

```python
# 使用 DVC (Data Version Control)
# dvc init
# dvc add data/
# dvc push
# git add data.dvc .gitignore
# git commit -m "add dataset v1"

# 数据版本与模型版本关联
class DataVersionManager:
    def __init__(self, repo_dir):
        self.repo_dir = repo_dir

    def log_version(self, data_hash, model_version, metrics):
        entry = {
            'data_hash': data_hash,
            'model_version': model_version,
            'metrics': metrics,
            'timestamp': time.time(),
        }
        with open(f'{self.repo_dir}/version_log.jsonl', 'a') as f:
            f.write(json.dumps(entry) + '\n')
```

### 5.2 数据管线编排

```python
class DataPipeline:
    def __init__(self):
        self.steps = []

    def add_step(self, name, func):
        self.steps.append({'name': name, 'func': func})
        return self

    def run(self, data):
        results = {'input': data}
        for step in self.steps:
            data = step['func'](data)
            results[step['name']] = data
        return results

pipeline = DataPipeline()
pipeline.add_step('validate', validate_data)
pipeline.add_step('deduplicate', deduplicate)
pipeline.add_step('augment', augment_data)
pipeline.add_step('split', split_dataset)

results = pipeline.run(raw_dataset)
```

---

## 本日关键词

`数据闭环`, `难例挖掘`, `主动学习`, `不确定性采样`, `多样性采样`, `MC Dropout`, `标签噪声`, `数据去重`, `数据质量检查`, `DVC`, `数据版本`, `数据管线`, `A/B测试`, `LossBasedMining`, `ConfidenceBasedMining`
