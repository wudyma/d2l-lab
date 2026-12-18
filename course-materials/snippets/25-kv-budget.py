"""常规 MHA/GQA 的 KV 张量预算；不是模型实测或 MLA 的内存公式。"""


def kv_bytes(tokens, kv_heads, batch=1, layers=32, head_dim=128, item_bytes=2):
    dims = (tokens, kv_heads, batch, layers, head_dim, item_bytes)
    if any(type(n) is not int or n <= 0 for n in dims):
        raise ValueError("维度与每元素字节数必须为正整数")
    return 2 * batch * layers * tokens * kv_heads * head_dim * item_bytes


tokens = 8192  # 修改为 32768，观察四倍增长
for heads in (32, 8, 1):
    memory = kv_bytes(tokens, heads) / 2**30
    print(f"KV heads={heads:2d}, 长度={tokens}, KV={memory:.3f} GiB")

# 一个头显式存储注意力分数的预算；FlashAttention 不需要保存整张矩阵。
score_bytes = tokens * tokens * 2
print(f"单头完整分数矩阵={score_bytes / 2**20:.1f} MiB")
print("这里只计 K/V；未计权重、激活、临时工作区与内存分配开销。")
