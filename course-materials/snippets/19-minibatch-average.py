losses = [1.0, 3.0, 2.0, 4.0, 10.0]
batch_size = 2
assert batch_size > 0
batches = [losses[i : i + batch_size] for i in range(0, len(losses), batch_size)]
means = [sum(batch) / len(batch) for batch in batches]
wrong = sum(means) / len(means)
correct = sum(
    mean * len(batch) for mean, batch in zip(means, batches, strict=True)
) / len(losses)
print("实际批量:", [len(batch) for batch in batches])
print("批次均值:", means)
print("直接平均批次均值:", round(wrong, 6))
print("按实际样本数加权:", round(correct, 6))
print("直接平均所有样本:", sum(losses) / len(losses))
