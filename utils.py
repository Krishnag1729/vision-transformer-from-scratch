# utils.py

import torch
from config import *
from dataset import get_dataloaders
import torch.nn as nn

def test_patch_embedding():

    train_loader, _ = get_dataloaders()
    data_point, label = next(iter(train_loader))

    print("Shape of data point:", data_point.shape)

    patch_embed = nn.Conv2d(
        num_channels,
        embedding_dim,
        kernel_size=patch_size,
        stride=patch_size
    )

    print("Patch Output Shape:", patch_embed(data_point).shape)