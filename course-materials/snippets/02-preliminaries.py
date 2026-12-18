def f(x):
    return (3 * x - 2) ** 2 / 2


x = 1.0
exact = 3 * (3 * x - 2)
for h in [1e-1, 1e-3, 1e-6, 1e-12]:
    numeric = (f(x + h) - f(x - h)) / (2 * h)
    print(f"h={h:.0e}, 导数={numeric:.8f}, 误差={abs(numeric - exact):.2e}")
