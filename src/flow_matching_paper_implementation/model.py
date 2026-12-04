import torch
from torch import nn
from torch.nn import functional as F


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.in_dim, config.dim)
        self.fcs = nn.ModuleList(
            [nn.Linear(config.dim, config.dim) for _ in range(config.n_layers)]
        )
        self.proj = nn.Linear(config.dim, config.out_dim)

    def forward(self, x, t, target=None):
        t = t.view(-1, 1)
        u = torch.cat([x, t], dim=1)
        u = F.gelu(self.fc1(u))
        for fc in self.fcs:
            u = F.gelu(fc(u))

        out = self.proj(u)
        loss = None
        if target is not None:
            loss = F.mse_loss(out, target)
        return out, loss
