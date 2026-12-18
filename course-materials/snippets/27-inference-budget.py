"""独立同分布的二元回答模型；理论概率，不是 LLM 实测。"""

from math import comb


def rates(p, k, shared=0.0):
    if not 0 <= p <= 1 or not 0 <= shared <= 1:
        raise ValueError("概率必须在 [0,1]")
    if type(k) is not int or k < 1 or k % 2 == 0:
        raise ValueError("投票次数必须为正奇数，避免平票")
    at_least_one = 1 - (1 - p) ** k
    majority = sum(
        comb(k, j) * p**j * (1 - p) ** (k - j) for j in range(k // 2 + 1, k + 1)
    )
    all_pass = p**k
    # 以 shared 概率整组复制同一个回答，否则独立采样。
    # 各次边际成功率仍为 p；shared=1 时完全相关。
    return tuple(
        shared * p + (1 - shared) * v for v in (at_least_one, majority, all_pass)
    )


p = 0.6
shared = 0.0  # 改为 1：复制答案不会增加覆盖面。
print(" k  至少一次正确  二元多数票   每次都正确")
for k in (1, 3, 5, 9):
    a, m, every = rates(p, k, shared)
    print(f"{k:2d}    {a:.5f}     {m:.5f}     {every:.5f}")
print("至少一次正确需要可靠验证器才能转化为最终正确答案。")
print("多答案任务、题目难度差异及候选相关性都会改变这些公式。")
