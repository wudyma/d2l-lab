from copy import deepcopy
from random import Random

BETA = 0.8
LEARNING_RATE = 0.05
batches = [(1.0, 2.0), (2.0, 3.0), (3.0, 5.0), (4.0, 7.0)]


# region update
def step(state, rng):
    batch_id = rng.randrange(len(batches))
    x, y = batches[batch_id]
    prediction = state["weight"] * x
    gradient = (prediction - y) * x  # d(0.5 * (prediction - y)**2) / dw
    state["velocity"] = BETA * state["velocity"] + gradient
    state["weight"] -= LEARNING_RATE * state["velocity"]
    state["step"] += 1
    return batch_id, state["weight"]


# endregion update


def run(state, rng, steps):
    return [step(state, rng) for _ in range(steps)]


# region restore
rng = Random(17)
state = {"weight": 0.0, "velocity": 0.0, "step": 0}
run(state, rng, 3)
saved = deepcopy(state), rng.getstate()
continuous = run(state, rng, 5)

restored = deepcopy(saved[0])
replay_rng = Random()
replay_rng.setstate(saved[1])
replayed = run(restored, replay_rng, 5)
assert replayed == continuous
# endregion restore

weights_only = {**saved[0], "velocity": 0.0}
replay_rng.setstate(saved[1])
no_momentum = run(weights_only, replay_rng, 5)
wrong_rng = run(deepcopy(saved[0]), Random(17), 5)
assert [row[0] for row in no_momentum] == [row[0] for row in continuous]
assert no_momentum[0][1] != continuous[0][1]
assert [row[0] for row in wrong_rng] != [row[0] for row in continuous]

for name, trace in [
    ("连续训练", continuous),
    ("完整恢复", replayed),
    ("丢失动量", no_momentum),
    ("随机状态重置", wrong_rng),
]:
    print(
        f"{name} | 批次 {[i for i, _ in trace]} | 权重 {[round(w, 4) for _, w in trace]}"
    )
