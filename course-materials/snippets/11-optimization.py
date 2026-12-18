from math import sqrt
from random import Random

rng = Random(7)
rows = []
for _ in range(256):
    a, b = rng.gauss(0, 1), rng.gauss(0, 10)
    rows.append((a, b, 2 * a - 0.5 * b + rng.gauss(0, 0.4)))
test = []
for _ in range(128):
    a, b = rng.gauss(0, 1), rng.gauss(0, 10)
    test.append((a, b, 2 * a - 0.5 * b + rng.gauss(0, 0.4)))

# 每种方法读取同一份批次索引，排除抽样差异。
batch_ids = [rng.sample(range(len(rows)), 16) for _ in range(120)]


def batch_gradient(data, indices, w):
    g0 = g1 = 0.0
    for i in indices:
        a, b, y = data[i]
        error = w[0] * a + w[1] * b - y
        g0 += error * a
        g1 += error * b
    return g0 / len(indices), g1 / len(indices)


def mse(data, w):
    return sum((w[0] * a + w[1] * b - y) ** 2 for a, b, y in data) / len(data)


# region optimize
def optimize(train, lr, beta):
    w = [0.0, 0.0]
    velocity = [0.0, 0.0]
    trace = []
    for step, indices in enumerate(batch_ids, start=1):
        gradient = batch_gradient(train, indices, w)
        for j in range(2):
            velocity[j] = beta * velocity[j] + gradient[j]
            w[j] -= lr * velocity[j]
        if step in (1, 20, 60, 120):
            trace.append(mse(train, w))
    return w, trace


# endregion optimize


# 只用训练数据估计特征尺度。将参数换回原特征坐标再计算测试误差。
scale = sqrt(sum(b * b for _, b, _ in rows) / len(rows))
scaled = [(a, b / scale, y) for a, b, y in rows]
results = {}
for name, train, test_scale, lr, beta in [
    ("原尺度 SGD", rows, 1.0, 0.003, 0.0),
    ("原尺度动量", rows, 1.0, 0.003, 0.85),
    ("缩放后 SGD", scaled, scale, 0.003, 0.0),
    ("缩放后较大步长 SGD", scaled, scale, 0.1, 0.0),
]:
    (w0, w1), trace = optimize(train, lr, beta)
    results[name] = mse(test, (w0, w1 / test_scale))
    train_losses = [f"{v:.3f}" for v in trace]
    print(f"{name} | 训练 MSE {train_losses} | 测试 MSE {results[name]:.3f}")
