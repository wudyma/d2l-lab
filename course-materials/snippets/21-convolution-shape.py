def output_size(n, kernel, padding=0, stride=1, dilation=1):
    if min(n, kernel, stride, dilation) <= 0 or padding < 0:
        raise ValueError("尺寸与步幅必须为正，填充非负")
    effective = dilation * (kernel - 1) + 1
    if n + 2 * padding < effective:
        raise ValueError("有效卷积核超过填充后的输入")
    return (n + 2 * padding - effective) // stride + 1


# %% 用枚举合法窗口独立核对公式
n, kernel, padding, stride, dilation = 7, 3, 1, 2, 1
out = output_size(n, kernel, padding, stride, dilation)
effective = dilation * (kernel - 1) + 1
starts = list(range(0, n + 2 * padding - effective + 1, stride))
in_channels, out_channels = 3, 8
parameters = out_channels * (in_channels * kernel * kernel + 1)
print("窗口起点（填充后的坐标）:", starts)
print("枚举输出宽度:", len(starts), "公式:", out)
print("输出 shape:", (2, out_channels, out, out))
print("含偏置的参数量:", parameters)
print("输入边长翻倍后的参数量仍为:", parameters)
