"""CPU-only checks for textbook mechanisms; no downloads or model training."""

import math

import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(17)
torch.set_num_threads(1)

# %% 自动微分：归约与 detach
w = torch.tensor([1.0, 2.0], requires_grad=True)
w.square().mean().backward()
assert torch.allclose(w.grad, torch.tensor([1.0, 2.0]))
x = torch.tensor(3.0, requires_grad=True)
(x.square() * x).backward()
full_gradient = x.grad.item()
x = torch.tensor(3.0, requires_grad=True)
(x.square().detach() * x).backward()
assert full_gradient == 27 and x.grad.item() == 9
print("mean 梯度:", w.grad.tolist(), "完整/分离梯度:", full_gradient, x.grad.item())


# %% 参数注册：有梯度不代表被优化器更新
class RegisteredScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.extra = torch.tensor(1.0, requires_grad=True)

    def forward(self, value):
        return (self.weight + self.extra) * value


model = RegisteredScale()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
model(torch.tensor(2.0)).backward()
assert model.weight.grad.item() == model.extra.grad.item() == 2
optimizer.step()
assert torch.isclose(model.weight, torch.tensor(0.8))
assert model.extra.item() == 1
assert list(dict(model.named_parameters())) == ["weight"]
print("注册参数:", list(dict(model.named_parameters())))

# %% BatchNorm：前向方差和运行方差的约定
bn = nn.BatchNorm1d(1, momentum=0.1, affine=False)
batch = torch.tensor([[1.0], [3.0]])
normalized = bn(batch)
expected = (batch - 2) / math.sqrt(1 + bn.eps)
assert torch.allclose(normalized, expected)
assert torch.allclose(bn.running_mean, torch.tensor([0.2]))
assert torch.allclose(bn.running_var, torch.tensor([1.1]))
bn.eval()
with torch.no_grad():
    left = bn(torch.tensor([[1.0], [3.0]]))[0]
    right = bn(torch.tensor([[1.0], [99.0]]))[0]
assert torch.equal(left, right)
print("BN 运行均值/方差:", bn.running_mean.tolist(), bn.running_var.tolist())
matrix = torch.tensor([[1.0, 3.0], [5.0, 7.0]])
batch_normalized = nn.BatchNorm1d(2, affine=False)(matrix)
layer_normalized = nn.LayerNorm(2, elementwise_affine=False)(matrix)
assert torch.allclose(
    batch_normalized, torch.tensor([[-1.0, -1.0], [1.0, 1.0]]), atol=1e-5
)
assert torch.allclose(
    layer_normalized, torch.tensor([[-1.0, 1.0], [-1.0, 1.0]]), atol=1e-5
)
print("BN/LN 分组核对通过")

# %% 卷积尺寸与投影残差
conv = nn.Conv2d(3, 8, kernel_size=3, padding=1, stride=2)
image = torch.zeros(2, 3, 7, 7)
assert conv(image).shape == (2, 8, 4, 4)
assert sum(p.numel() for p in conv.parameters()) == 224
feature = torch.randn(2, 16, 8, 8)
main = nn.Conv2d(16, 32, 3, stride=2, padding=1)(feature)
shortcut = nn.Conv2d(16, 32, 1, stride=2)(feature)
assert main.shape == shortcut.shape == (2, 32, 4, 4)
assert (main + shortcut).shape == (2, 32, 4, 4)
print("卷积 shape:", tuple(conv(image).shape), "参数量: 224")

# %% 整体范数裁剪
parameter = nn.Parameter(torch.zeros(2))
parameter.grad = torch.tensor([3.0, 4.0])
old_norm = nn.utils.clip_grad_norm_([parameter], 2.0)
assert old_norm.item() == 5
assert torch.allclose(parameter.grad, torch.tensor([1.2, 1.6]), atol=1e-5)
print("裁剪后的梯度:", parameter.grad.tolist())

# %% 多头注意力：用 T != d 暴露轴错误
B, T, D, heads = 2, 3, 8, 2
width = D // heads
inputs = torch.randn(B, T, D)
projections = [nn.Linear(D, D, bias=False) for _ in range(3)]
q, k, v = [
    layer(inputs).reshape(B, T, heads, width).transpose(1, 2) for layer in projections
]
scores = q @ k.transpose(-2, -1) / math.sqrt(width)
blocked = torch.ones(T, T, dtype=torch.bool).triu(1)
weights = scores.masked_fill(blocked, float("-inf")).softmax(-1)
assert scores.shape == (2, 2, 3, 3)
assert torch.allclose(weights.sum(-1), torch.ones(B, heads, T))
assert torch.all(weights.masked_select(blocked) == 0)
context = weights @ v
assert context.shape == (2, 2, 3, 4)
merged = context.transpose(1, 2).reshape(B, T, D)
output = nn.Linear(D, D, bias=False)(merged)
assert output.shape == (2, 3, 8)
print("注意力得分/输出:", tuple(scores.shape), tuple(output.shape))

# %% Embedding：查表、one-hot 和重复索引梯度
embedding = nn.Embedding(4, 3)
with torch.no_grad():
    embedding.weight.copy_(torch.arange(12.0).reshape(4, 3))
ids = torch.tensor([2, 0, 2])
lookup = embedding(ids)
assert torch.equal(lookup, F.one_hot(ids, 4).float() @ embedding.weight)
lookup.sum().backward()
assert torch.equal(
    embedding.weight.grad,
    torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [0.0, 0.0, 0.0]]),
)
print("嵌入行的梯度:", embedding.weight.grad.tolist())

# %% 正弦位置编码：两个位置、四个维度
position = torch.arange(2.0).reshape(-1, 1)
frequency = 10000 ** (-torch.arange(0, 4, 2).float() / 4)
encoding = torch.zeros(2, 4)
encoding[:, 0::2] = torch.sin(position * frequency)
encoding[:, 1::2] = torch.cos(position * frequency)
assert torch.equal(encoding[0], torch.tensor([0.0, 1.0, 0.0, 1.0]))
assert torch.allclose(
    encoding[1],
    torch.tensor([math.sin(1), math.cos(1), math.sin(0.01), math.cos(0.01)]),
)
print("位置编码:", encoding.tolist())
print("全部教材机制核对通过")
