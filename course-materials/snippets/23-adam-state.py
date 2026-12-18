import math


def adam_trace(gradients, lr=0.1, beta1=0.9, beta2=0.999, corrected=True):
    w, m, v, trace = 1.0, 0.0, 0.0, []
    for t, g in enumerate(gradients, 1):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        mh = m / (1 - beta1**t) if corrected else m
        vh = v / (1 - beta2**t) if corrected else v
        step = lr * mh / (math.sqrt(vh) + 1e-8)
        w -= step
        trace.append((t, g, m, v, step, w))
    return trace


# %% 预设梯度，用于隔离优化器机制；不是训练损失曲线
trace = adam_trace([2.0, 0.0, -2.0])
print("t, g, m, v, 更新量, 参数")
for row in trace:
    print([round(x, 6) for x in row])
uncorrected = adam_trace([2.0], corrected=False)[0][4]
print("关闭偏差校正后的首步:", round(uncorrected, 6))
