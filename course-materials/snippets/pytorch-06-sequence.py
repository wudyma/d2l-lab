import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)


# region data
def make_sequences(size, min_length, max_length, seed):
    rng = torch.Generator().manual_seed(seed)
    lengths = torch.randint(min_length, max_length + 1, (size,), generator=rng)
    bits = torch.randint(0, 2, (size, max_length), generator=rng)
    labels = bits[:, 0].clone()
    x = torch.zeros(size, max_length, 3)
    x[:, :, 0] = 2 * bits - 1  # 起始信号与独立干扰比特
    x[:, 0, 1] = 1  # “写入”标记
    x[torch.arange(size), lengths - 1, 2] = 1  # “读取”标记
    x[torch.arange(max_length)[None, :] >= lengths[:, None]] = 0
    return x, lengths, labels


# endregion data


class SequenceClassifier(nn.Module):
    def __init__(self, recurrent_layer):
        super().__init__()
        self.encoder = recurrent_layer(input_size=3, hidden_size=16, batch_first=True)
        self.classifier = nn.Linear(16, 2)

    # region read
    def forward(self, x, lengths):
        states, _ = self.encoder(x)  # (B, T, 16)
        rows = torch.arange(x.size(0), device=x.device)
        last_valid = states[rows, lengths - 1]  # (B, 16)
        return self.classifier(last_valid)  # (B, 2)

    # endregion read


train_data = make_sequences(1024, 6, 18, seed=10)
matched = make_sequences(384, 6, 18, seed=20)
longer = make_sequences(384, 24, 36, seed=30)


def train(recurrent_layer):
    torch.manual_seed(7)
    model = SequenceClassifier(recurrent_layer)
    batches = DataLoader(
        TensorDataset(*train_data),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(4),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    model.train()
    for _ in range(22):
        for x, lengths, labels in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x, lengths), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def score(model, data):
    x, lengths, labels = data
    logits = model(x, lengths)
    assert logits.shape == (len(labels), 2)
    changed = x.clone()
    changed[torch.arange(x.size(1))[None, :] >= lengths[:, None]] = 23.0
    torch.testing.assert_close(logits, model(changed, lengths))
    # 负对照：误把批次最大长度当作每条样本的有效长度。
    wrong_lengths = torch.full_like(lengths, x.size(1))
    wrong_logits = model(changed, wrong_lengths)
    return (
        (logits.argmax(dim=1) == labels).float().mean().item(),
        (wrong_logits.argmax(dim=1) == labels).float().mean().item(),
    )


metrics = {}
for layer in (nn.RNN, nn.GRU):
    model = train(layer)
    count = sum(param.numel() for param in model.parameters())
    metrics[layer.__name__] = score(model, matched), score(model, longer)
    (short, _), (long, wrong) = metrics[layer.__name__]
    print(
        f"{layer.__name__} | 参数 {count} | 长度 6–18: {short:.1%}"
        f" | 长度 24–36: {long:.1%} | 误读填充后的预测: {wrong:.1%}"
    )

assert metrics["GRU"][0][0] > 0.95
assert metrics["GRU"][1][0] > metrics["GRU"][1][1] + 0.2
print("右填充扰动未改变最后有效位置的预测")
