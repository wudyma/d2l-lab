x = [0, 0, 1, 1, 1, 0, 0]
kernel = [1, -1]
stride = 1
y = [
    sum(x[i + j] * v for j, v in enumerate(kernel))
    for i in range(0, len(x) - len(kernel) + 1, stride)
]
print("像素:", x)
print("响应:", y)
print("输出长度:", len(y))
