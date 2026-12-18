"""一维高斯流的 Euler 采样：给定解析速度场，不进行神经网络训练。"""

from math import sqrt


def velocity(x, t):
    # X0~N(0,1), X1~N(2,1)，独立；Xt=(1-t)X0+tX1。
    # E[X1-X0 | Xt=x]，推导见前沿讲义。
    variance = (1 - t) ** 2 + t**2
    return 2 + (2 * t - 1) / variance * (x - 2 * t)


def exact(x0, t):
    return 2 * t + sqrt((1 - t) ** 2 + t**2) * x0


def euler(x0, steps):
    if type(steps) is not int or steps <= 0:
        raise ValueError("步数必须为正整数")
    x, dt = x0, 1 / steps
    for n in range(steps):
        x += dt * velocity(x, n * dt)
    return x


x0 = 1.0
print("初始点", x0, "解析终点", exact(x0, 1))
for steps in (1, 2, 8, 32, 128):
    end = euler(x0, steps)
    print(f"步数={steps:3d}  终点={end:.6f}  误差={abs(end - exact(x0, 1)):.6f}")
print("一步 Euler 对 x0=-1,0,1 的终点:", [euler(x, 1) for x in (-1, 0, 1)])
print("增加采样步数减少本例离散化误差；不能修复学错的速度场。")
