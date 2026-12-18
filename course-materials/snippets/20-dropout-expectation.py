import random


def dropout(values, p, rng, rescale=True):
    if not 0 <= p <= 1:
        raise ValueError("p 必须在 [0, 1] 内")
    if p == 1:
        return [0.0 for _ in values]
    return [
        x / (1 - p) if rescale else x
        for x in [v if rng.random() >= p else 0.0 for v in values]
    ]


# %% 固定随机性，比较相同掩码有无缩放
values, p, trials = [2.0, 4.0], 0.5, 4000
rng_scaled, rng_plain = random.Random(7), random.Random(7)
scaled = [dropout(values, p, rng_scaled) for _ in range(trials)]
plain = [dropout(values, p, rng_plain, False) for _ in range(trials)]
mean_scaled = [sum(row[i] for row in scaled) / trials for i in range(len(values))]
mean_plain = [sum(row[i] for row in plain) / trials for i in range(len(values))]
print("前四次带缩放输出:", scaled[:4])
print("带缩放经验均值:", mean_scaled, "理论:", values)
print("不缩放经验均值:", mean_plain, "理论:", [x * (1 - p) for x in values])
print("评估时:", values)
