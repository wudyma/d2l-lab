"""低秩更新的列空间、合并等价性与训练参数量；不训练大模型。"""


def matvec(matrix, vector):
    if not matrix or not vector or any(len(row) != len(vector) for row in matrix):
        raise ValueError("矩阵每行的长度必须等于输入向量长度")
    return [sum(a * b for a, b in zip(row, vector, strict=True)) for row in matrix]


W = [[1, 0, 0], [0, 1, 0]]  # 冻结的 2×3 基础权重
A = [[1, 0, -1]]  # r=1，形状 1×3
B = [[2], [1]]  # 形状 2×1；缩放 alpha/r 取 1
x = [3, 2, 1]
delta = [[row[0] * a for a in A[0]] for row in B]
merged = [
    [w + d for w, d in zip(row_w, row_d, strict=True)]
    for row_w, row_d in zip(W, delta, strict=True)
]
base = matvec(W, x)
update = matvec(B, matvec(A, x))
unmerged_output = [w + d for w, d in zip(base, update, strict=True)]
merged_output = matvec(merged, x)
print("基础输出:", base, "更新:", update)
print("分支与合并输出:", unmerged_output, merged_output)

# 任意输入的输出改变量都沿 B 的列方向 (2,1)。
for vector in ([3, 2, 1], [1, 0, 1], [0, 0, 1]):
    print("输入", vector, "输出改变量", matvec(delta, vector))
d_in = d_out = 4096
rank = 8  # 改秩只改变下列预算，不会改变上面的 r=1 玩具矩阵。
trainable = rank * (d_in + d_out)
full = d_in * d_out
print(f"4096×4096 层: LoRA={trainable}, 全量={full}, 比例={trainable / full:.5%}")
print("LoRA 仍需保存基础权重；训练显存不会直接变成这个比例。")
