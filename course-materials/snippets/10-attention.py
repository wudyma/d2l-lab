from math import exp, sqrt

q = [1.0, 0.0]
keys = [[1, 0], [0, 1], [-1, 0]]
values = [10, 20, 30]
temperature = 1.0
scores = [
    sum(a * b for a, b in zip(q, k, strict=True)) / sqrt(2) / temperature for k in keys
]
weights = [exp(s - max(scores)) for s in scores]
weights = [w / sum(weights) for w in weights]
print("注意力:", [round(w, 4) for w in weights])
print("输出:", round(sum(w * v for w, v in zip(weights, values, strict=True)), 4))
