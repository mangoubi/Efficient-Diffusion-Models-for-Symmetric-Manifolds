import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn as nn
import torch.optim as optim

class LabeledDataset(Dataset):
    """
    Dataset class for labeled data.
    """
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        """
        Returns the number of samples in the dataset.
        """
        return len(self.data)

    def __getitem__(self, idx):
        """
        Retrieves a sample and its label by index.
        """
        return self.data[idx], self.labels[idx]

class BinaryClassifier(nn.Module):
    """
    A binary classification model using a feedforward neural network.
    """
    def __init__(self, input_size, manifold, device):
        super(BinaryClassifier, self).__init__()
        if manifold.name == 'Special Orthogonal':
            input_size = input_size ** 2
        elif manifold.name == 'Unitary':
            input_size = 2 * input_size ** 2
        self.model = nn.Sequential(
            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Linear(512, 64),
            nn.ReLU(),
            # nn.Linear(512, 256),
            # nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid() 
        )
        self.dim = input_size
        self.device=device

    def forward(self, x):
        if x.dtype == torch.complex64:
            x = torch.view_as_real(x)
        x = x.reshape(-1, self.dim)
        return self.model(x)