"""Quadratic convergence and exact minibatch moments; standard library only."""

from itertools import product
from math import isclose

# H = diag(1, 10). Try eta = 0.2 (boundary), then 0.21 (unstable).
eigenvalues = (1.0, 10.0)
eta = 0.16
steps = 20
batch_size = 2


def trajectory(eigenvalues, eta, steps, initial=(2.0, 1.0)):
    if len(eigenvalues) != len(initial) or not eigenvalues:
        raise ValueError("One eigenvalue per coordinate is required")
    if any(value <= 0 for value in eigenvalues) or steps < 0 or eta < 0:
        raise ValueError("Use positive eigenvalues and nonnegative steps/eta")
    states = [tuple(initial)]
    for _ in range(steps):
        states.append(
            tuple(
                (1 - eta * value) * x
                for value, x in zip(eigenvalues, states[-1], strict=True)
            )
        )
    return states


def loss(state):
    return sum(value * x * x / 2 for value, x in zip(eigenvalues, state, strict=True))


states = trajectory(eigenvalues, eta, steps)
rho = max(abs(1 - eta * value) for value in eigenvalues)
print(f"eta={eta}, stability threshold={2 / max(eigenvalues):.3f}, rho={rho:.6f}")
for t in (0, steps // 2, steps):
    print(f"t={t:2d}, coordinates={states[t]}, loss={loss(states[t]):.8f}")


# Enumerate equally probable batches sampled independently WITH replacement.
# No Monte Carlo error: compare the full distribution with Var(g)/B.
def batch_moments(gradients, size):
    if not gradients or not 1 <= size <= 5:
        raise ValueError("Use nonempty gradients and batch size 1..5")
    averages = [sum(batch) / size for batch in product(gradients, repeat=size)]
    mean = sum(averages) / len(averages)
    variance = sum((g - mean) ** 2 for g in averages) / len(averages)
    return mean, variance


gradients = (-2.0, 0.0, 4.0)
mean, variance = batch_moments(gradients, batch_size)
single_mean, single_variance = batch_moments(gradients, 1)
print(f"B={batch_size}: E[g_B]={mean:.6f}, Var(g_B)={variance:.6f}")
print(f"theory: E[g]={single_mean:.6f}, Var(g)/B={single_variance / batch_size:.6f}")
assert isclose(mean, single_mean, abs_tol=1e-12)
assert isclose(variance, single_variance / batch_size, abs_tol=1e-12)
print("Exact batch moments agree with the theorem.")
