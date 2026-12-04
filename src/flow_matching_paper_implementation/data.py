from torch.utils.data import Dataset, DataLoader
import torch


class TargetDistributionDataset(Dataset):
    def __init__(self, n_samples=10000, seed=0):
        mean = torch.tensor([5.0, 10.0])
        cov = torch.tensor([[5.0, 2.0], [2.0, 5.0]])

        generator = torch.Generator().manual_seed(seed)
        sqrt_cov = torch.linalg.cholesky(cov)
        X = torch.randn((n_samples, mean.shape[0]), generator=generator)
        self.data = X @ sqrt_cov.T + mean

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def build_loader(batch_size, shuffle=True, n_samples=10000, seed=0):
    ds = TargetDistributionDataset(n_samples=n_samples, seed=seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
    )


def infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch
