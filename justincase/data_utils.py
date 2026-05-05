import numpy as np
from torch.utils.data import Subset, DataLoader


def partition_dataset_dirichlet(dataset, num_clients, alpha=0.5, seed=42):
    """
    Non-IID partition using Dirichlet distribution over class labels.
    Returns a list of torch.utils.data.Subset objects.
    """
    rng = np.random.default_rng(seed)
    labels = np.array(dataset.targets)
    classes = np.unique(labels)

    client_indices = [[] for _ in range(num_clients)]

    for cls in classes:
        cls_indices = np.where(labels == cls)[0]
        rng.shuffle(cls_indices)

        proportions = rng.dirichlet(alpha * np.ones(num_clients))
        proportions = proportions / proportions.sum()

        split_points = (np.cumsum(proportions) * len(cls_indices)).astype(int)[:-1]
        splits = np.split(cls_indices, split_points)

        for client_id, split in enumerate(splits):
            client_indices[client_id].extend(split.tolist())

    for idxs in client_indices:
        rng.shuffle(idxs)

    return [Subset(dataset, idxs) for idxs in client_indices]


def build_client_loaders(dataset, num_clients, batch_size, alpha=0.5, seed=42):
    subsets = partition_dataset_dirichlet(dataset, num_clients, alpha=alpha, seed=seed)
    loaders = [
        DataLoader(subset, batch_size=batch_size, shuffle=True)
        for subset in subsets
    ]
    return loaders