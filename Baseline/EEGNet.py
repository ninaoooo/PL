import torch.nn as nn
import torch
class EEGNet(nn.Module):
    def __init__(self, T, num_class, num_channel):
        super(EEGNet, self).__init__()
        self.F1 = 8
        self.F2 = 16
        self.D = 2
        self.T = T
        self.n_classes = num_class
        self.channels = num_channel
        self.kernelLength = self.T // 2  # half of the sample rate
        self.drop_out = 0.25
        self.block1 = nn.Sequential(
            # input shape (1, C, T) (1,62,200)
            nn.Conv2d(in_channels=1, out_channels=self.F1, kernel_size=(1, self.kernelLength),
                      padding=(0, self.kernelLength // 2), bias=False),  # output shape (F1, C, T)
            nn.BatchNorm2d(self.F1)
        )

        self.block2 = nn.Sequential(
            # input shape (F1, C, T) (8,62,200)
            nn.Conv2d(in_channels=self.F1, out_channels=self.F1 * self.D, kernel_size=(self.channels, 1),
                      groups=self.F1, bias=False),  # output shape (self.F1*self.MyNet, 1, T)
            nn.BatchNorm2d(self.F1 * self.D),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),  # output shape (self.F1*self.MyNet, 1, T//4)
            nn.Dropout(p=self.drop_out)  # output shape (self.F1*self.MyNet, 1, T//4) (32,1,T//4)
        )

        self.block3 = nn.Sequential(
            # input shape (self.F1*self.MyNet, 1, T/4)
            nn.Conv2d(in_channels=self.F1 * self.D, out_channels=self.F1 * self.D, kernel_size=(1, 16),
                      padding=(0, 8), groups=self.F1 * self.D, bias=False),
            # output shape (self.F2, 1, T/4) (16, 1, T//4)
            nn.Conv2d(in_channels=self.F1 * self.D, out_channels=self.F2, kernel_size=(1, 1), bias=False),
            # output shape (self.F2, 1, T/4)
            nn.BatchNorm2d(self.F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),  # output shape (self.F2, 1, T/4/8)
            nn.Dropout(p=self.drop_out)  # output shape (self.F2, 1, T/32)
        )

        with torch.no_grad():
            dummy = torch.randn(1, 1, self.channels, self.T)  # batch=1
            out = self.block1(dummy)
            out = self.block2(out)
            out = self.block3(out)
            flatten_dim = out.view(1, -1).shape[1]
            # print(f"[EEGNet] Flatten dim = {flatten_dim}")

        self.ClassifierBlock = nn.Sequential(
            nn.Linear(in_features=flatten_dim, out_features=128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=num_class, bias=False),
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = x.view(x.size(0), -1)
        x = self.ClassifierBlock(x)
        return x