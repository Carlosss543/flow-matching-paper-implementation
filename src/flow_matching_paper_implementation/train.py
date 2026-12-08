import torch
from src.flow_matching_paper_implementation.config import TrainConfig, MLPConfig
from src.flow_matching_paper_implementation.trainer import Trainer
from src.flow_matching_paper_implementation.inference import euler
from src.flow_matching_paper_implementation.utils import (
    plot_density,
    plot_densities_over_time,
    plot_path
)

config = TrainConfig()
model_config = MLPConfig()

trainer = Trainer(config, model_config)
trainer.train_eval()

x0 = trainer.initial_distribution(batch_size=10_000, dim=2)
if config.name == "VE":
    x0 = x0 * config.sigma_max
x1 = euler(trainer.model, x0, n_steps=100)

mean = torch.mean(x1, dim=0)
cov = torch.cov(x1.T)

target_mean = torch.tensor([5.0, 10.0])
target_cov = torch.tensor([[5.0, 2.0], [2.0, 5.0]])

print(f"empirical mean {mean}\n empirical cov {cov}")
print(f"target mean {target_mean}\n target cov {target_cov}")


plot_path(trainer.model, trainer.device, name=config.name, sigma_max = config.sigma_max)
