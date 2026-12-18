from math import fsum, isclose

# 四个 worker 的有效 token 数不同。每个列表是一维参数的逐 token 梯度。
shards = [[1.0, 2.0, 3.0, 4.0], [-2.0, -1.0], [], [8.0]]


# region reduce
def aggregate(shards):
    local = [(fsum(gradients), len(gradients)) for gradients in shards]
    total_count = sum(count for _, count in local)
    if total_count == 0:
        raise ValueError("全局批次没有有效 token")
    correct = fsum(total for total, _ in local) / total_count
    means = [total / count for total, count in local if count]
    wrong = fsum(means) / len(means)
    return local, correct, wrong


# endregion reduce


local, correct, wrong = aggregate(shards)
serial = fsum(g for gradients in shards for g in gradients) / sum(map(len, shards))
assert isclose(correct, serial)
print("每卡 (梯度和, 有效数):", local)
print(f"串行 / 带权聚合: {serial:.4f} / {correct:.4f}")
print(f"非空卡均值再平均: {wrong:.4f}")

# 独立演示强扩展的时延。参数是教学假设，不是硬件实测。
baseline_ms = 40.0
for devices in (1, 2, 4, 8, 16):
    serial_ms = 4.0
    parallel_ms = 36.0 / devices
    communication_ms = 1.2 * (devices - 1)
    latency = serial_ms + parallel_ms + communication_ms
    print(f"{devices:2d} 卡 | {latency:4.1f} ms | 加速 {baseline_ms / latency:.2f}×")
