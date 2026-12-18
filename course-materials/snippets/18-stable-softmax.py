import math


def softmax(z):
    shifted = [x - max(z) for x in z]
    values = [math.exp(x) for x in shifted]
    return [x / sum(values) for x in values]


def cross_entropy(z, label):
    shifted = [x - max(z) for x in z]
    return math.log(sum(math.exp(x) for x in shifted)) - shifted[label]


# %% 对比数值稳定性与公共平移
logits, label = [1000.0, 1001.0, 999.0], 1
try:
    print("直接取指数:", math.exp(logits[0]))
except OverflowError:
    print("直接取指数溢出；改用减去最大值。")
probs = softmax(logits)
loss = cross_entropy(logits, label)
print("概率:", [round(p, 6) for p in probs])
print("交叉熵:", round(loss, 6))
print("公共平移后:", round(cross_entropy([x + 10000 for x in logits], label), 6))

# %% 中心差分独立核对解析梯度
analytic = [p - (j == label) for j, p in enumerate(probs)]
h, numerical = 1e-3, []
for j in range(len(logits)):
    left, right = logits[:], logits[:]
    left[j] -= h
    right[j] += h
    numerical.append(
        (cross_entropy(right, label) - cross_entropy(left, label)) / (2 * h)
    )
max_error = max(abs(a - b) for a, b in zip(analytic, numerical, strict=True))
print("解析梯度:", [round(x, 6) for x in analytic])
print("最大差分误差:", round(max_error, 9))
