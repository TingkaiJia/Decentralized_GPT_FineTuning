import torch
from torchvision.datasets import MNIST, FashionMNIST


def _load_from_dataset(dataset, rank, world_size, batch_size, pin_memory=True, shuffle=True, num_workers=0):

    sampler = torch.utils.data.distributed \
                .DistributedSampler(dataset,
                                    rank=rank,
                                    num_replicas=world_size,
                                    shuffle=shuffle)

    loader = torch.utils.data \
                .DataLoader(dataset,
                            batch_size=batch_size,
                            sampler=sampler,
                            pin_memory=pin_memory,
                            num_workers=num_workers)

    return loader


def _load_from_dataset_nondistributed(dataset, rank, world_size, batch_size, pin_memory=True, shuffle=True, num_workers=0):

    sampler = torch.utils.data.RandomSampler(dataset)

    loader = torch.utils.data \
                .DataLoader(dataset,
                            batch_size=batch_size,
                            sampler=sampler,
                            pin_memory=pin_memory,
                            num_workers=num_workers)

    return loader


class SortedMNIST(MNIST):
    def __init__(self, *args, rank=0, world_size=1, **kwargs):
        self.rank = rank
        self.world_size = world_size
        super().__init__(*args, **kwargs)
    def _load_data(self):
        data, targets = super()._load_data()
        if self.train:
            keys = targets.unique()
            max_samples = min([(targets == k).sum() for k in keys]).item()
            mask = targets == self.rank
            data = data[mask][:max_samples].detach()
            targets = targets[mask][:max_samples].detach()
        return data, targets


def load_mnist(rank, world_size, batch_size, val_batch_size=100, shuffle=False, num_workers=0, sort=False):
    import torchvision.transforms as tf

    transform = tf.Compose([tf.ToTensor(),
                            tf.Normalize((0.1307,), (0.3081,))])
    download = rank == 0
    if not sort:
        train_data = MNIST('~/data', train=True, transform=transform, download=download)
        train_loader = _load_from_dataset(train_data, rank, world_size, batch_size, shuffle=shuffle, num_workers=num_workers)

    else:
        train_data = SortedMNIST('~/data', rank=rank, train=True, transform=transform, download=download)
        train_loader = _load_from_dataset_nondistributed(train_data, rank, world_size, batch_size, shuffle=shuffle, num_workers=num_workers)

    # full_train_loader is used to calculate the full gradient norm.
    full_train_data = MNIST('~/data', train=True, transform=transform, download=download)
    full_train_loader = _load_from_dataset(full_train_data, 0, 1, val_batch_size, shuffle=False,
                                           num_workers=num_workers)

    val_data = MNIST('~/data', train=False, transform=transform, download=download)
    val_loader = _load_from_dataset(val_data, 0, 1, val_batch_size, shuffle=False, num_workers=num_workers)

    # print(f"Rank {rank}: train_loader samples = {len(train_loader.dataset)}")
    # print(f"Rank {rank}: full_train_loader samples = {len(full_train_loader.dataset)}")
    # print(f"Rank {rank}: val_loader samples = {len(val_loader.dataset)}")

    return train_loader, val_loader, full_train_loader


class SortedFashionMNIST(FashionMNIST):
    def __init__(self, *args, rank=0, world_size=1, **kwargs):
        self.rank = rank
        self.world_size = world_size
        super().__init__(*args, **kwargs)

    def _load_data(self):
        data, targets = super()._load_data()
        if self.train:
            # 统计每个标签的数量
            counts = {int(k): int((targets == k).sum()) for k in targets.unique()}
            print(f"[Rank {self.rank}] Label counts before filtering: {counts}")

            # 找到最小样本数
            max_samples = min(counts.values())

            # 过滤当前 rank 的标签
            mask = targets == self.rank
            data = data[mask][:max_samples].detach()
            targets = targets[mask][:max_samples].detach()

            # 输出过滤后的数量
            print(f"[Rank {self.rank}] Using label {self.rank}, samples: {len(targets)}")

        return data, targets


def load_fashion_mnist(rank, world_size, batch_size, val_batch_size=100, shuffle=False, num_workers=0, sort=False):
    import torchvision.transforms as tf

    transform = tf.Compose([tf.ToTensor(),
                            tf.Normalize((0.2860,), (0.3530,))])  # FashionMNIST的均值和标准差
    download = rank == 0
    if not sort:
        train_data = FashionMNIST('~/data', train=True, transform=transform, download=download)
        train_loader = _load_from_dataset(train_data, rank, world_size, batch_size, shuffle=shuffle, num_workers=num_workers)

    else:
        train_data = SortedFashionMNIST('~/data', rank=rank, train=True, transform=transform, download=download)
        train_loader = _load_from_dataset_nondistributed(train_data, rank, world_size, batch_size, shuffle=shuffle, num_workers=num_workers)

    # full_train_loader is used to calculate the full gradient norm.
    full_train_data = FashionMNIST('~/data', train=True, transform=transform, download=download)
    full_train_loader = _load_from_dataset(full_train_data, 0, 1, val_batch_size, shuffle=False,
                                           num_workers=num_workers)

    val_data = FashionMNIST('~/data', train=False, transform=transform, download=download)
    val_loader = _load_from_dataset(val_data, 0, 1, val_batch_size, shuffle=False, num_workers=num_workers)

    print(f"Rank {rank}: train_loader samples = {len(train_loader.dataset)}")
    print(f"Rank {rank}: full_train_loader samples = {len(full_train_loader.dataset)}")
    print(f"Rank {rank}: val_loader samples = {len(val_loader.dataset)}")

    return train_loader, val_loader, full_train_loader

