import torch
from torch import nn

torch.manual_seed(7)
torch.set_num_threads(1)
X = torch.randn(160, 2)
y = X @ torch.tensor([[2.0], [-3.0]]) + 1.0
X_train, X_valid = X[:128], X[128:]
y_train, y_valid = y[:128], y[128:]
model = nn.Linear(2, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
loss_fn = nn.MSELoss()
history = []
for epoch in range(100):
    model.train()
    optimizer.zero_grad()
    loss = loss_fn(model(X_train), y_train)
    loss.backward()
    optimizer.step()
    model.eval()
    with torch.no_grad():
        valid = loss_fn(model(X_valid), y_valid).item()
    history.append((loss.item(), valid))
    if epoch % 25 == 0:
        print(epoch, history[-1])
assert history[-1][1] < 0.001
print("权重:", model.weight.detach(), "偏置:", model.bias.detach())
