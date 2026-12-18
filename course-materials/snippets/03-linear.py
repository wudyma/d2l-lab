data = [(-2, -3), (-1, -1), (0, 1), (1, 3), (2, 5)]
w, b, lr = 0.0, 0.0, 0.1
for epoch in range(40):
    errors = [w * x + b - y for x, y in data]
    dw = sum(e * x for e, (x, y) in zip(errors, data, strict=True)) / len(data)
    db = sum(errors) / len(data)
    w, b = w - lr * dw, b - lr * db
    if epoch % 10 == 0:
        print(epoch, "L=", round(sum(e * e for e in errors) / 10, 5))
print("w,b:", round(w, 4), round(b, 4))
