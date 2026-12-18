import math


def masked_means(losses, lengths):
    if len(losses) != len(lengths) or not losses:
        raise ValueError("批量与有效长度必须一一对应")
    if any(n <= 0 or n > len(row) for row, n in zip(losses, lengths, strict=True)):
        raise ValueError("本实验每句必须至少有一个有效词元")
    sums = [sum(row[:n]) for row, n in zip(losses, lengths, strict=True)]
    token_mean = sum(sums) / sum(lengths)
    sentence_mean = sum(s / n for s, n in zip(sums, lengths, strict=True)) / len(
        lengths
    )
    return token_mean, sentence_mean


# %% 占位位置的 99 不应进入目标函数
losses, lengths = [[0.2, 0.4, 0.6], [0.5, 99.0, 99.0]], [3, 1]
token_mean, sentence_mean = masked_means(losses, lengths)
wrong = sum(sum(row[:n]) for row, n in zip(losses, lengths, strict=True)) / sum(
    map(len, losses)
)
padded = [row + [999.0, 999.0] for row in losses]
print("有效词元均值:", round(token_mean, 6))
print("逐句均值再平均:", round(sentence_mean, 6))
print("错误地除以填充长度:", round(wrong, 6))
print("增加 PAD 后:", masked_means(padded, lengths))
print("词元平均对应 PPL:", round(math.exp(token_mean), 6))
