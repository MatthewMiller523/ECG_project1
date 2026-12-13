#this is a class because I'm going to deal with datasets as an opject. Ideally, this keeps things together
#better than functions. idk

import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

class ECG_Dataset(Dataset):
    def __init__(self, X, Y):
        '''
        X: [N, seq_len, num_features]
        Y: [N]
        Z: [N, 
        '''
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.Y = torch.as_tensor(Y.to_numpy(dtype=np.float32), dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x_i = self.X[idx]
        y_i = self.Y[idx]
        return x_i, y_i

class ECG_md_Dataset(Dataset):
    def __init__(self, X, Y, Z, device="cpu"):
        self.X = torch.as_tensor(X, dtype=torch.float32, device=device)
        self.Y = torch.as_tensor(Y, dtype=torch.float32, device=device)
        self.Z = torch.as_tensor(Z, dtype=torch.float32, device=device)
        if not len(self.X) == len(self.Y) == len(self.Z):
            raise ValueError("Signals, labels and metadata must have equal lengths")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx], self.Z[idx]


class ECGLoader:
    """Batch tensors on their storage device, shuffling only for training."""
    def __init__(self, dataset, batch_size, shuffle=False):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        ds = self.dataset
        if self.shuffle:
            order = torch.randperm(len(ds), device=ds.X.device)
            for idx in order.split(self.batch_size):
                if idx.numel():
                    yield tuple(t.index_select(0, idx) for t in (ds.X, ds.Y, ds.Z))
        else:
            for start in range(0, len(ds), self.batch_size):
                yield ds[start:start + self.batch_size]
