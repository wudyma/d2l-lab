def relu(x):
    return max(0.0, x)


for x1, x2 in [(0, 0), (0, 1), (1, 0), (1, 1)]:
    h1 = relu(x1 - x2)
    h2 = relu(x2 - x1)
    y = h1 + h2
    print((x1, x2), "预测:", y, "标签:", x1 ^ x2)
