"""在同一批变长序列上比较循环网络、门控循环网络与因果 Transformer。"""

import math
import sys
from pathlib import Path

import matplotlib
import torch
from torch import nn
from torch.nn import functional as F

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(1)
torch.manual_seed(7)
D, HEADS = 16, 4
COLORS = ["#305c86", "#128477", "#b04d24"]


def show(fig, stem):
    fig.tight_layout()
    if "ipykernel" in sys.modules:
        plt.show()
    elif __name__ == "__main__":
        out = Path("outputs/rnn-transformer")
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{stem}.png", dpi=160, bbox_inches="tight")
        print(out / f"{stem}.png")
    plt.close(fig)


print("PyTorch", torch.__version__, "· CPU · 无需下载数据")


# %%
def pulse(w, steps=6):
    state = 0.0
    states = []
    for t in range(steps):
        state = math.tanh(float(t == 0) + w * state)
        states.append(state)
    return states


for w in (0.0, 0.5, 1.2):
    print(f"w={w:.1f}", " → ".join(f"{h:.3f}" for h in pulse(w)))


def shared_gradient(cut):
    # 单独用线性递推，保留相同的前向计算。
    w = torch.tensor(0.5, requires_grad=True)
    h1 = w * 1.0
    h2 = w * (h1.detach() if cut else h1)
    loss = h2.square() / 2
    loss.backward()
    return h2.item(), w.grad.item()


print("完整与截断 (h₂, dL/dw)", shared_gradient(False), shared_gradient(True))


# %%
def make_batch(size, low, high, seed):
    rng = torch.Generator().manual_seed(seed)
    lengths = torch.randint(low, high + 1, (size,), generator=rng)
    bits = torch.randint(0, 2, (size, high), generator=rng)
    x = torch.zeros(size, high, 3)
    x[..., 0] = bits * 2 - 1
    x[:, 0, 1] = 1
    x[torch.arange(size), lengths - 1, 2] = 1
    x[torch.arange(high) >= lengths[:, None]] = 0
    return x, lengths, bits[:, 0].clone()


def read_last(states, lengths):
    return states[torch.arange(len(lengths)), lengths - 1]


x, lengths, labels = make_batch(2, 4, 6, 10)
print("通道顺序   bit   write   read")
print(x.int())
print("长度", lengths.tolist(), "标签", labels.tolist())
print("正确读取行", read_last(x, lengths).int().tolist())


# %%
class Recurrent(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.core = layer(3, D, batch_first=True)
        self.head = nn.Linear(D, 2)

    def encode(self, x, lengths):
        states, _ = self.core(x)
        return states, None

    def forward(self, x, lengths):
        states, _ = self.encode(x, lengths)
        return self.head(read_last(states, lengths))


def unroll(core, x):
    h = x.new_zeros(len(x), core.hidden_size)
    trajectory = []
    for xt in x.unbind(dim=1):
        incoming = F.linear(xt, core.weight_ih_l0, core.bias_ih_l0)
        memory = F.linear(h, core.weight_hh_l0, core.bias_hh_l0)
        h = torch.tanh(incoming + memory)
        trajectory.append(h)
    return torch.stack(trajectory, dim=1)


rnn = Recurrent(nn.RNN)
states, final = rnn.core(x)
manual = unroll(rnn.core, x)
torch.testing.assert_close(manual, states)
print("输入 → 逐步状态 → 分类得分", x.shape, states.shape, rnn(x, lengths).shape)
print("h_n", final.shape, "手写与内置最大误差", (manual - states).abs().max().item())


# %%
def gru_step(core, xt, h):
    # PyTorch 把三个门对应的线性层拼到一起，顺序为 r、z、n。
    xr, xz, xn = F.linear(xt, core.weight_ih_l0, core.bias_ih_l0).chunk(3, -1)
    hr, hz, hn = F.linear(h, core.weight_hh_l0, core.bias_hh_l0).chunk(3, -1)
    reset = torch.sigmoid(xr + hr)
    keep = torch.sigmoid(xz + hz)
    candidate = torch.tanh(xn + reset * hn)
    return keep * h + (1 - keep) * candidate, keep


gru = Recurrent(nn.GRU)
first_two, _ = gru.core(x[:, :2])
second, keep = gru_step(gru.core, x[:, 1], first_two[:, 0])
torch.testing.assert_close(second, first_two[:, 1])
print("第 2 步前四个保留门", keep[0, :4].detach().round(decimals=3))
print("输入权重", rnn.core.weight_ih_l0.shape, "→", gru.core.weight_ih_l0.shape)


# %%
def positions(t, width):
    angle = torch.arange(t)[:, None] / (10000 ** (torch.arange(0, width, 2) / width))
    return torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(1)


def masks(lengths, time, causal=True):
    index = torch.arange(time)
    padding = index >= lengths[:, None]
    future = index[None, :] > index[:, None]
    blocked = padding[:, None, None, :] | (future if causal else False)
    if blocked.all(-1).any():
        raise ValueError("每行至少要有一个合法的键")
    return blocked


print("第二条样本的可见区域，1 表示可读")
print((~masks(lengths, x.size(1))[1, 0]).int())
print("位置 0 和 1 的四维向量", positions(2, 4))


# %%
def attention(z, layer, blocked):
    b, t, d = z.shape
    heads, width = layer.num_heads, d // layer.num_heads
    qkv = F.linear(z, layer.in_proj_weight, layer.in_proj_bias)
    q, k, v = [
        part.reshape(b, t, heads, width).transpose(1, 2)
        for part in qkv.chunk(3, dim=-1)
    ]
    scores = q @ k.transpose(-2, -1) / math.sqrt(width)
    weights = scores.masked_fill(blocked, -torch.inf).softmax(-1)
    context = (weights @ v).transpose(1, 2).reshape(b, t, d)
    return layer.out_proj(context), weights


layer = nn.MultiheadAttention(D, HEADS, batch_first=True)
z = torch.randn(2, 6, D)
blocked = masks(lengths, 6)
context, weights = attention(z, layer, blocked)
reference, reference_weights = layer(
    z,
    z,
    z,
    attn_mask=blocked.expand(-1, HEADS, -1, -1).flatten(0, 1),
    average_attn_weights=False,
)
torch.testing.assert_close(context, reference)
torch.testing.assert_close(weights, reference_weights)
torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
assert weights.masked_select(blocked).count_nonzero() == 0
print("逐头权重", weights.shape, "合头投影", context.shape, "已与参考层核对")


# %%
class Transformer(nn.Module):
    """单个 Pre-LN 自注意力块。这里用因果掩码做序列分类。"""

    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(3, D)
        self.norm1, self.norm2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.mha = nn.MultiheadAttention(D, HEADS, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))
        self.head = nn.Linear(D, 2)

    def encode(self, x, lengths, *, causal=True, use_position=True, cut=False):
        tokens = self.embed(x)
        if use_position:
            tokens = tokens + positions(x.size(1), D)
        blocked = masks(lengths, x.size(1), causal)
        if cut:
            blocked[torch.arange(len(x)), 0, lengths - 1, 0] = True
        mixed, weights = attention(self.norm1(tokens), self.mha, blocked)
        h = tokens + mixed
        y = h + self.ffn(self.norm2(h))
        return y, weights

    def forward(self, x, lengths):
        y, _ = self.encode(x, lengths)
        return self.head(read_last(y, lengths))


block = Transformer()
out, maps = block.encode(x, lengths)
print("输入、块输出、分类", x.shape, out.shape, block(x, lengths).shape)
print("每个头的权重", maps.shape)


# %%
@torch.no_grad()
def information_check(model):
    # 从第 4 步开始翻转比特，观察第 1–3 步的输出。
    original = x.clone()
    changed = x.clone()
    changed[:, 3:, 0] *= -1
    for causal in (True, False):
        before, _ = model.encode(original, lengths, causal=causal)
        after, _ = model.encode(changed, lengths, causal=causal)
        diff = (before[:, :3] - after[:, :3]).abs().max().item()
        print(f"因果掩码 {str(causal):5}  前三步最大变化 {diff:.6f}")
        if causal:
            torch.testing.assert_close(before[:, :3], after[:, :3])
        else:
            assert diff > 1e-6

    # 取消两种顺序线索后，全长序列中的行交换只会重排输出。
    perm = torch.tensor([2, 0, 1, 5, 3, 4])
    full = torch.tensor([6])
    for use_position in (False, True):

        def encode(seq, pos=use_position):
            return model.encode(seq, full, causal=False, use_position=pos)[0]

        expected = encode(original[:1])[:, perm]
        actual = encode(original[:1, perm])
        print(
            f"位置编码 {str(use_position):5}  重排误差 {(expected - actual).abs().max().item():.6f}"
        )
        if not use_position:
            torch.testing.assert_close(expected, actual)


information_check(block)
# %%
train = make_batch(1024, 6, 18, 10)
matched = make_batch(384, 6, 18, 20)
longer = make_batch(384, 24, 36, 30)


@torch.no_grad()
def accuracy(model, batch):
    inputs, sizes, targets = batch
    predictions = model(inputs, sizes).argmax(-1)
    return (predictions == targets).float().mean().item()


def fit(factory, epochs=12):
    torch.manual_seed(7)
    model = factory()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    rng = torch.Generator().manual_seed(4)
    losses = []
    for _ in range(epochs):
        model.train()
        total = 0.0
        for ids in torch.randperm(len(train[0]), generator=rng).split(64):
            inputs, sizes, targets = (v[ids] for v in train)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(inputs, sizes), targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(ids)
        losses.append(total / len(train[0]))
    return model.eval(), losses


factories = {
    "RNN": lambda: Recurrent(nn.RNN),
    "GRU": lambda: Recurrent(nn.GRU),
    "Transformer": Transformer,
}
models, history = {}, {}
for name, factory in factories.items():
    model, curve = fit(factory)
    models[name], history[name] = model, curve
    count = sum(p.numel() for p in model.parameters())
    print(
        f"{name:12} 参数 {count:5}  损失 {curve[0]:.3f} → {curve[-1]:.3f}"
        f"  6–18 步 {accuracy(model, matched):6.1%}  24–36 步 {accuracy(model, longer):6.1%}"
    )
# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for (name, net), color, marker in zip(
    models.items(), COLORS, ["o", "s", "^"], strict=True
):
    losses = history[name]
    axes[0].plot(
        range(1, len(losses) + 1), losses, marker=marker, color=color, label=name
    )
    steps = [6, 12, 18, 24, 30, 36, 48, 64]
    scores = [accuracy(net, make_batch(256, t, t, 100 + t)) for t in steps]
    axes[1].plot(steps, scores, marker=marker, color=color, label=name, alpha=0.85)
axes[0].set(xlabel="Epoch", ylabel="Mean cross-entropy", title="Same training batches")
axes[1].axvspan(6, 18, color="#dae7ef", alpha=0.6, label="Train lengths")
axes[1].axhline(0.5, ls=":", color="#59687a", label="Chance")
axes[1].set(
    xlabel="Sequence length", ylabel="Accuracy", ylim=(0, 1.06), title="Length transfer"
)
for ax in axes:
    ax.legend(fontsize=8)
    ax.grid(alpha=0.15)
show(fig, "learning")
# %%
probe, sizes, target = make_batch(1, 12, 12, 31)
pair = probe.repeat(2, 1, 1)
pair[1, 0, 0] *= -1
sizes = sizes.repeat(2)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
with torch.no_grad():
    for (name, net), color, marker in zip(
        models.items(), COLORS, ["o", "s", "^"], strict=True
    ):
        trajectory, _ = net.encode(pair, sizes)
        delta = (trajectory[0] - trajectory[1]).norm(dim=-1)
        axes[0].plot(range(1, 13), delta, marker=marker, color=color, label=name)
        prob = net(pair, sizes).softmax(-1)[:, 1]
        print(f"{name:12}  P(标签为 1)   原始 {prob[0]:.4f}   翻转后 {prob[1]:.4f}")
    _, maps = models["Transformer"].encode(pair, sizes)
    read_weights = maps[0, :, -1]
    print("真实标签", target.item(), "→", 1 - target.item())
axes[0].set(xlabel="Time step", ylabel="L2 distance", title="Flip only the first bit")
axes[0].legend()
axes[0].grid(alpha=0.15)
im = axes[1].imshow(read_weights, aspect="auto", vmin=0, vmax=1, cmap="Blues")
axes[1].set(
    xticks=range(12),
    xticklabels=range(1, 13),
    yticks=range(HEADS),
    yticklabels=range(1, HEADS + 1),
    xlabel="Key position",
    ylabel="Head",
    title="Attention at the READ step",
)
fig.colorbar(im, ax=axes[1], label="Weight")
show(fig, "first-bit")


# %%
@torch.no_grad()
def padding_check(net):
    inputs, sizes, _ = matched
    changed = inputs.clone()
    changed[torch.arange(inputs.size(1)) >= sizes[:, None]] = 5.0
    clean = net(inputs, sizes)
    perturbed = net(changed, sizes)
    torch.testing.assert_close(clean, perturbed)
    wrong = net.head(net.encode(changed, sizes)[0][:, -1])
    return (clean - perturbed).abs().max().item(), (clean - wrong).abs().max().item()


for name, net in models.items():
    valid, wrong = padding_check(net)
    print(
        f"{name:12}  填充扰动后最大得分变化 {valid:.6f}   误读末列与正确读取相差 {wrong:.4f}"
    )


# %%
@torch.no_grad()
def cut_path(net):
    if isinstance(net, Recurrent):
        # 丢掉第一步的状态，从零状态开始处理完全相同的后缀。
        hidden, _ = net.core(pair[:, 1:])
    else:
        # 一层模型中，读取行不再能看第一个键，其余行照常计算。
        hidden, _ = net.encode(pair, sizes, cut=True)
    return net.head(hidden[:, -1])


for name, net in models.items():
    cut_logits = cut_path(net)
    torch.testing.assert_close(cut_logits[0], cut_logits[1])
    print(name, "切断后 P(标签为 1)", cut_logits.softmax(-1)[:, 1].tolist())
