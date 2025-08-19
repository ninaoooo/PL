import torch.nn as nn
import torch

import torch
import torch.nn as nn
import torch.nn.functional as F


class BrainNetEmbedding(nn.Module):
    def __init__(self, num_channel, num_class, T, embedding_dim=32):
        super(BrainNetEmbedding, self).__init__()
        activef = nn.SELU  # SELU 激活

        # Conv2D 层定义
        self.conv1 = nn.Conv2d(1, 128, kernel_size=(1, 15))
        self.pool1 = nn.AvgPool2d(kernel_size=(1, 2))
        self.drop1 = nn.Dropout(0.3)

        self.conv2 = nn.Conv2d(128, 32, kernel_size=(1, 15))
        self.pool2 = nn.AvgPool2d(kernel_size=(1, 2))
        self.drop2 = nn.Dropout(0.3)

        self.conv3 = nn.Conv2d(32, 16, kernel_size=(1, 15))
        self.pool3 = nn.AvgPool2d(kernel_size=(1, 2))
        self.drop3 = nn.Dropout(0.3)

        self.conv4 = nn.Conv2d(16, 8, kernel_size=(1, 15))
        self.pool4 = nn.AvgPool2d(kernel_size=(1, 2))
        self.drop4 = nn.Dropout(0.3)

        self.conv5 = nn.Conv2d(8, 4, kernel_size=(1, 15))
        self.pool5 = nn.AvgPool2d(kernel_size=(1, 2))
        self.drop5 = nn.Dropout(0.3)

        # 激活
        self.activation = activef()

        flatten_dim = self._get_flattened_size(num_channel, T)

        self.ClassifierBlock = nn.Sequential(
            nn.Linear(in_features=flatten_dim, out_features=128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=num_class, bias=False),
        )

    def _get_flattened_size(self, chn, sn):
        """用 dummy tensor 计算 Flatten 后的大小"""
        with torch.no_grad():
            x = torch.zeros(1, 1, chn, sn)
            x = self.pool1(self.activation(self.conv1(x)))
            x = self.drop1(x)
            x = self.pool2(self.activation(self.conv2(x)))
            x = self.drop2(x)
            x = self.pool3(self.activation(self.conv3(x)))
            x = self.drop3(x)
            x = self.pool4(self.activation(self.conv4(x)))
            x = self.drop4(x)
            x = self.pool5(self.activation(self.conv5(x)))
            x = self.drop5(x)
            return x.numel()

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.pool1(self.activation(self.conv1(x)))
        x = self.drop1(x)

        x = self.pool2(self.activation(self.conv2(x)))
        x = self.drop2(x)

        x = self.pool3(self.activation(self.conv3(x)))
        x = self.drop3(x)

        x = self.pool4(self.activation(self.conv4(x)))
        x = self.drop4(x)

        x = self.pool5(self.activation(self.conv5(x)))
        x = self.drop5(x)

        x = x.view(x.size(0), -1)
        x = self.ClassifierBlock(x)
        return x

