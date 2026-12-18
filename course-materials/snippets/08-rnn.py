from math import tanh

sequence = [1.0] + [0.0] * 9
weight = 0.8
h = 0.0
for t, x in enumerate(sequence):
    h = tanh(x + weight * h)
    print(t, round(h, 4), "█" * int(abs(h) * 30))
