from dataclasses import dataclass


@dataclass
class MLPConfig:
    in_dim: int = 3  # size of x + size of t
    out_dim: int = 2  # size of x
    dim: int = 64
    n_layers: int = 5

@dataclass
class TrainConfig:
    lr: float = 5e-4
    batch_size: int = 256
    n_steps: int = 3000
    sigma_min: float = 1e-4
    seed: int = 0
