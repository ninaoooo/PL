import torch
from torch.utils.data import TensorDataset,DataLoader

def splite_data_by_direction(path, idx):
    data = torch.load(path)
    samples = data["data"]
    labels = data["labels"]
    dire_labels = data["dire_labels"]
    mask = torch.isin(dire_labels, torch.tensor(idx))
    samples = samples[mask]
    labels = labels[mask]
    return samples, labels