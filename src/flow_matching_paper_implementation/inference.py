import torch

"""
Solve the equation diff from 0 to 1 with euler
"""


def euler(model, x0, n_steps=100):
    model.eval()
    x = x0
    dt = 1.0 / n_steps
    B = x.size(0)
    t = torch.zeros((B, 1), device=x.device)
    traj = []
    for i in range(n_steps):
        v, _ = model(x, t)
        x = x + v * dt
        t += dt
    return x
