from torch.utils.data import Dataset, DataLoader
import torch
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal


class TargetDistributionDataset(Dataset):
    def __init__(self, n_samples=10000, seed=0, dist="gaussian"):
        if dist == "gaussian":
            mean = torch.tensor([5.0, 10.0])
            cov = torch.tensor([[5.0, 2.0], [2.0, 5.0]])

            gaussian = MultivariateNormal(mean, covariance_matrix=cov)
            X = gaussian.sample((n_samples,))

        if dist == "gmm":
            means = torch.tensor([[5.0, 10.0], [-5.0, 10.0]])
            covs = torch.tensor([[[5.0, 2.0], [2.0, 5.0]], [[4.0, -2.0], [-2.0, 4.0]]])
            mix = Categorical(
                torch.ones(
                    2,
                )
            )
            comp = MultivariateNormal(means, covariance_matrix=covs)
            gmm = MixtureSameFamily(mix, comp)
            X = gmm.sample((n_samples,))
        self.data = X

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def build_loader(batch_size, dist="gaussian", shuffle=True, n_samples=10000, seed=0):
    ds = TargetDistributionDataset(n_samples=n_samples, seed=seed, dist=dist)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
    )


def infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch
