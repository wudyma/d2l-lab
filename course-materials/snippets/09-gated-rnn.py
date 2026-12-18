z = 0.8
h = 0.0
for t, candidate in enumerate([1.0] * 3 + [0.0] * 7):
    h = z * h + (1 - z) * candidate
    print(t, round(h, 4), "█" * int(h * 40))
