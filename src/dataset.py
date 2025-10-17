
import numpy as np
import torch
from torch.utils.data import Dataset

class NPYImageDataset(Dataset):
    """Dataset for images/labels stored as .npy arrays.

    images.npy: shape (N, H, W, C) in uint8 or float32
    labels.npy: shape (N,) in int [0..num_classes-1]
    """
    def __init__(self, images_path: str, labels_path: str, normalize=True):
        self.images = np.load(images_path, mmap_mode='r')
        self.labels = np.load(labels_path, mmap_mode='r')
        assert self.images.shape[0] == self.labels.shape[0], "Image/label count mismatch"
        self.normalize = normalize

    def __len__(self):
        return self.labels.shape[0]

    def __getitem__(self, idx):
        img = self.images[idx]  # (H, W, C)
        if img.dtype != np.float32:
            img = img.astype(np.float32)
        if self.normalize:
            img = img / 255.0
        # Move channel last -> channel first
        img = np.moveaxis(img, -1, 0)  # (C, H, W)
        x = torch.from_numpy(img)  # float32
        y = int(self.labels[idx])  # python int
        y = torch.tensor(y, dtype=torch.long)
        return x, y
