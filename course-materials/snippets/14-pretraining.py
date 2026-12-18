from collections import Counter
from math import exp, log1p
from random import Random

sentences = [
    "行列式 矩阵 逆矩阵",
    "矩阵 逆矩阵 线性变换",
    "行列式 矩阵 线性变换",
    "样本 概率 分布",
    "概率 分布 期望",
    "样本 概率 期望",
]
corpus = [sentence.split() for sentence in sentences]
counts = Counter(word for sentence in corpus for word in sentence)
words = sorted(counts)
word_ids = {word: i for i, word in enumerate(words)}
encoded = [[word_ids[word] for word in sentence] for sentence in corpus]
pairs = [
    (center, sentence[j])
    for sentence in encoded
    for i, center in enumerate(sentence)
    for j in (i - 1, i + 1)
    if 0 <= j < len(sentence)
]
rng = Random(7)
width = 6
input_table = [[rng.uniform(-0.1, 0.1) for _ in range(width)] for _ in words]
output_table = [[0.0] * width for _ in words]
population = list(range(len(words)))
frequency_weights = [counts[word] ** 0.75 for word in words]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def sigmoid(x):
    z = exp(-abs(x))
    return 1 / (1 + z) if x >= 0 else z / (1 + z)


# region train_pair
def update(center, context, target, lr):
    u, v = input_table[center], output_table[context]
    score = dot(u, v)
    grad = sigmoid(score) - target
    for j in range(width):
        old_u, old_v = u[j], v[j]
        u[j] -= lr * grad * old_v
        v[j] -= lr * grad * old_u
    signed = score if target else -score
    return max(0.0, -signed) + log1p(exp(-abs(signed)))


# endregion train_pair


for epoch in range(100):
    rng.shuffle(pairs)
    total = 0.0
    for center, positive in pairs:
        total += update(center, positive, 1, lr=0.05)
        weights = frequency_weights.copy()
        weights[positive] = 0
        for negative in rng.choices(population, weights=weights, k=3):
            total += update(center, negative, 0, lr=0.05)
    if epoch in (0, 24, 99):
        print(
            f"第 {epoch + 1:3d} 轮 | 逐二元判别在线损失 {total / (4 * len(pairs)):.3f}"
        )

query = "矩阵"
scores = {
    word: dot(input_table[word_ids[query]], output_table[word_ids[word]])
    for word in words
    if word != query
}
print(
    f"{query} → 上下文分数:",
    sorted(
        ((word, round(score, 3)) for word, score in scores.items()),
        key=lambda item: -item[1],
    ),
)
assert scores["逆矩阵"] > scores["分布"]
