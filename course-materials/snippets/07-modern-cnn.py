from math import hypot


def transpose_apply(matrix, vector):
    return tuple(
        sum(row[i] * g for row, g in zip(matrix, vector, strict=True)) for i in range(2)
    )


def forward(x, layers, residual):
    for (a, b), (c, d) in layers:
        u, v = x
        branch = (a * u + b * v, c * u + d * v)
        x = (u + branch[0], v + branch[1]) if residual else branch
    return x


# region backprop
def backward(layers, output_gradient, residual):
    gradient = output_gradient
    norms = [hypot(*gradient)]
    for matrix in reversed(layers):
        branch = transpose_apply(matrix, gradient)
        if residual:
            gradient = tuple(g + d for g, d in zip(gradient, branch, strict=True))
        else:
            gradient = branch
        norms.append(hypot(*gradient))
    return gradient, norms


# endregion backprop


# 两个矩阵的乘积依赖顺序。完整分支在反传时逆序执行。
layers = [((0.2, 0.3), (0.0, -0.1)), ((-0.2, 0.0), (0.4, 0.1))] * 4
x = (0.6, -0.2)
output_gradient = (1.0, -0.5)


def objective(x, residual):
    return sum(
        w * z
        for w, z in zip(output_gradient, forward(x, layers, residual), strict=True)
    )


for residual in (False, True):
    gradient, norms = backward(layers, output_gradient, residual)
    h = 1e-5
    finite_differences = tuple(
        (
            objective(tuple(v + h * (i == j) for j, v in enumerate(x)), residual)
            - objective(tuple(v - h * (i == j) for j, v in enumerate(x)), residual)
        )
        / (2 * h)
        for i in range(2)
    )
    error = max(abs(a - b) for a, b in zip(gradient, finite_differences, strict=True))
    assert error < 1e-8
    label = "残差链" if residual else "普通链"
    print(f"{label} | 范数（输出→输入）:", " → ".join(f"{v:.3g}" for v in norms))
    print(f"  输入梯度 {tuple(round(v, 6) for v in gradient)} | 差分误差 {error:.2g}")
