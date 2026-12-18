import math

import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(7)
torch.set_num_threads(1)
BATCH, TIME, WIDTH, HEADS = 2, 6, 12, 3
attention = nn.MultiheadAttention(WIDTH, HEADS, batch_first=True).eval()
x = torch.randn(BATCH, TIME, WIDTH)
lengths = torch.tensor([6, 4])


# region mask
def make_masks(lengths, time):
    positions = torch.arange(time, device=lengths.device)
    padding = positions[None, :] >= lengths[:, None]  # (B, T)
    future = positions[None, :] > positions[:, None]  # (Tq, Tk)
    blocked = future[None, None, :, :] | padding[:, None, None, :]
    return future, padding, blocked  # blocked: (B, 1, T, T)


# endregion mask


# region attention
def manual_attention(x, layer, blocked):
    batch, time, width = x.shape
    heads = layer.num_heads
    head_dim = width // heads
    projected = F.linear(x, layer.in_proj_weight, layer.in_proj_bias)
    q, k, v = [
        part.reshape(batch, time, heads, head_dim).transpose(1, 2)
        for part in projected.chunk(3, dim=-1)
    ]
    scores = q @ k.transpose(-1, -2) / math.sqrt(head_dim)
    weights = scores.masked_fill(blocked, -torch.inf).softmax(dim=-1)
    context = (weights @ v).transpose(1, 2).reshape(batch, time, width)
    return layer.out_proj(context), weights


# endregion attention


future, padding, blocked = make_masks(lengths, TIME)
assert not blocked.all(dim=-1).any()  # 本例右填充，且每句至少一个词元

with torch.inference_mode():
    output, weights = manual_attention(x, attention, blocked)
    reference, reference_weights = attention(
        x,
        x,
        x,
        attn_mask=future,
        key_padding_mask=padding,
        average_attn_weights=False,
    )
    torch.testing.assert_close(output, reference)
    torch.testing.assert_close(weights, reference_weights)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(BATCH, HEADS, TIME))
    assert weights.masked_select(blocked).count_nonzero() == 0

    future_x = x.clone()
    future_x[0, 4:] += 50
    future_output, _ = manual_attention(future_x, attention, blocked)
    torch.testing.assert_close(output[0, :4], future_output[0, :4])

    padding_x = x.clone()
    padding_x[1, lengths[1] :] += 50
    padding_output, _ = manual_attention(padding_x, attention, blocked)
    torch.testing.assert_close(output[~padding], padding_output[~padding])

    # 负对照：移除因果约束后，未来输入会影响前缀。
    padding_only = padding[:, None, None, :]
    open_before, _ = manual_attention(x, attention, padding_only)
    open_after, _ = manual_attention(future_x, attention, padding_only)
    leak = (open_before[0, :4] - open_after[0, :4]).abs().max().item()
    assert leak > 1e-3

print("输出、逐头权重形状:", tuple(output.shape), tuple(weights.shape))
print("第二句、第一头、最后一个有效 query 的权重:", weights[1, 0, 3])
print(f"移除因果约束后，前缀输出最大变化: {leak:.4f}")
print("手写实现与参考层一致；未来位置与右填充扰动检查通过")
