train = [(0, 1), (1, 3), (2, 5), (3, 7)]
offset = 0  # 将测试标签整体平移，训练数据保持原样
test = [(x, 2 * x + 1 + offset) for x in (4, 5)]
baseline = sum(y for x, y in train) / len(train)


def mse(predict, data):
    return sum((predict(x) - y) ** 2 for x, y in data) / len(data)


print("均值基线:", mse(lambda x: baseline, test))
w, b = 2.0, 1.0
print("线性模型:", mse(lambda x: w * x + b, test))
