import math

from torch.optim import AdamW
import torch

from src.flow_matching_paper_implementation.model import MLP
from src.flow_matching_paper_implementation.data import infinite_loader, build_loader


class Trainer:
    def __init__(self, config, model_config):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = MLP(model_config)
        self.model.to(self.device)
        self.optimizer = AdamW(self.model.parameters(), lr=config.lr)
        self.config = config
        self.train_loader = infinite_loader(
            build_loader(
                batch_size=config.batch_size,
                dist="gmm",
                shuffle=True,
                n_samples=10000,
                seed=config.seed,
            )
        )
        self.val_loader = build_loader(
            batch_size=config.batch_size,
            shuffle=False,
            n_samples=1000,
            seed=config.seed + 1,
        )

    def initial_distribution(self, batch_size, dim, name="OT"):
        return torch.randn((batch_size, dim), device=self.device)

    def conditional_flow(self, x, x1, t, name="OT"):
        sigma_min = self.config.sigma_min
        sigma_max = self.config.sigma_max
        if name == "OT":
            return (1 - (1 - sigma_min) * t) * x + t * x1
        if name == "VE":
            return sigma_min * (sigma_max / sigma_min) ** (1 - t) * x + x1
        if name == "VP":
            # these formulas are ai generated but they are good, but maybe
            # rewrite it
            beta_min = self.config.beta_min
            beta_max = self.config.beta_max
            s = 1. - t
            T_s = beta_min * s + 0.5 * (beta_max - beta_min) * (s ** 2)
            alpha_s = torch.exp(-0.5 * T_s)
            sigma_s = torch.sqrt(torch.clamp(1.0 - alpha_s ** 2, min=1e-8))
            return  sigma_s * x + alpha_s * x1

    def conditional_field(self, x0, x1, t, name="OT"):
        sigma_min = self.config.sigma_min
        sigma_max = self.config.sigma_max
        if name == "OT":
            return x1 - (1 - sigma_min) * x0
        if name == "VE":
            sigma_1_t = sigma_min * (sigma_max / sigma_min) ** (1 - t)
            return -1.0 * math.log(sigma_max / sigma_min) * sigma_1_t * x0
        if name == "VP":
            beta_min = self.config.beta_min
            beta_max = self.config.beta_max
            s = 1. - t
            beta_s = beta_min + s * (beta_max - beta_min)
            T_s = beta_min * s + 0.5 * (beta_max - beta_min) * (s ** 2)
            alpha_s = torch.exp(-0.5 * T_s)
            sigma_s = torch.sqrt(torch.clamp(1.0 - alpha_s ** 2, min=1e-8))
            return 0.5 * beta_s * (alpha_s * x1 - (alpha_s ** 2 / sigma_s) * x0)


    def step_loss(self, x1):
        name = self.config.name
        B, T = x1.size()
        t = torch.rand((B, 1), device=self.device)
        x0 = self.initial_distribution(B, T)
        target = self.conditional_field(x0, x1, t, name=name)
        flow = self.conditional_flow(x0, x1, t, name=name)
        pred, loss = self.model(flow, t, target)
        return pred, loss

    def train_step(self, step):
        self.model.train()
        self.optimizer.zero_grad()
        x1 = next(self.train_loader)
        x1 = x1.to(self.device)
        pred, loss = self.step_loss(x1)
        loss.backward()
        self.optimizer.step()

        if step % 10 == 0:
            loss = loss.item()
            print(f"step {step} | loss {loss:.6f}")

    @torch.no_grad()
    def eval_step(self, step):
        self.model.eval()
        total_loss = 0.0
        for x1 in self.val_loader:
            x1 = x1.to(self.device)
            _, loss = self.step_loss(x1)
            total_loss += loss.item()
        total_loss = total_loss / len(self.val_loader)
        print(f"eval | step {step} | total_loss {total_loss:.6f}")

    def train_eval(self):
        for step in range(self.config.n_steps):
            self.train_step(step)
            if step % 100 == 0:
                self.eval_step(step)
