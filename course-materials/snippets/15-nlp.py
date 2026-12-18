from math import exp
from random import Random


def make_scores(seed):
    """模拟工单分类的模型分数。恰有 10% 的工单需要人工升级。"""
    rng = Random(seed)
    rows = []
    for index in range(400):
        label = int(index % 10 == 0)
        logit = rng.gauss(-1.7 + 1.8 * label, 1.0)
        rows.append((1 / (1 + exp(-logit)), label))
    return rows


# region metrics
def metrics(rows, threshold):
    tp = fp = fn = tn = 0
    for score, label in rows:
        pred = score >= threshold
        tp += pred and label == 1
        fp += pred and label == 0
        fn += not pred and label == 1
        tn += not pred and label == 0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return (tp, fp, fn, tn), (tp + tn) / len(rows), precision, recall, f1


# endregion metrics


validation, test = make_scores(10), make_scores(20)
candidates = [step / 20 for step in range(21)]
required_recall = 0.80
options = [(t, metrics(validation, t)) for t in candidates]
feasible = [(t, m) for t, m in options if m[3] >= required_recall]
# 先满足召回率要求，再最大化 precision。同分时优先选更高的阈值。
selected, validation_metrics = max(feasible, key=lambda pair: (pair[1][2], pair[0]))
print(f"验证集选定阈值 {selected:.2f}，召回率={validation_metrics[3]:.3f}")
_, accuracy, _, _, f1 = metrics(test, 1.0)  # 所有样本预测为负类
for name, threshold in [("多数类", 1.0), ("固定阈值", 0.5), ("验证集选阈值", selected)]:
    counts, acc, precision, recall, score = metrics(test, threshold)
    print(
        f"{name} | TP/FP/FN/TN={counts} | acc={acc:.3f}"
        f" precision={precision:.3f} recall={recall:.3f} F1={score:.3f}"
    )
