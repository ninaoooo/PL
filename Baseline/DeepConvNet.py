import torch.nn as nn
import torch


def choose_act_func(act_name):
    if act_name == 'elu':
        return nn.ELU()
    elif act_name == 'relu':
        return nn.ReLU()
    elif act_name == 'lrelu':
        return nn.LeakyReLU()
    else:
        raise TypeError('activation_function type not defined.')
class DeepConvNet(nn.Module):
    def __init__(self, act_func, num_channel, num_class, T):
        super(DeepConvNet, self).__init__()
        self.block1 = nn.Sequential()
        # [B, 1, 2, 750] -> [B, 25, 2, 750]
        self.block1.add_module('conv1', nn.Conv2d(1, 25, (1, 10), bias=False))
        # [B, 25, 2, 750] -> [B, 25, 1, 750]
        self.block1.add_module('conv2', nn.Conv2d(25, 25, (num_channel, 1), bias=False))
        self.block1.add_module('norm1', nn.BatchNorm2d(25))
        self.block1.add_module('act1', choose_act_func(act_func))
        # [B, 25, 2, 750] -> [B, 25, 1, 373]
        self.block1.add_module('pool1', nn.MaxPool2d((1, 3), stride=(1, 3)))
        self.block1.add_module('drop1', nn.Dropout(p=0.5))

        self.block2 = nn.Sequential()
        # [B, 25, 1, 373] -> [B, 50, 1, 373]
        self.block2.add_module('conv3', nn.Conv2d(25, 50, (1, 10), bias=False))
        self.block2.add_module('norm2', nn.BatchNorm2d(50))
        self.block2.add_module('act2', choose_act_func(act_func))
        # [B, 50, 1, 373] -> [B, 50, 1, 184]
        self.block2.add_module('pool2', nn.MaxPool2d((1, 3), stride=(1, 3)))
        self.block2.add_module('drop2', nn.Dropout(p=0.5))

        self.block3 = nn.Sequential()
        # [B, 50, 1, 184] -> [B, 100, 1, 184]
        self.block3.add_module('conv4', nn.Conv2d(50, 100, (1, 10), bias=False))
        self.block3.add_module('norm3', nn.BatchNorm2d(100))
        self.block3.add_module('act3', choose_act_func(act_func))
        # [B, 100, 1, 184] -> [B, 100, 1, 90]
        self.block3.add_module('pool3', nn.MaxPool2d((1, 3), stride=(1, 3)))
        self.block3.add_module('drop3', nn.Dropout(p=0.5))

        self.block4 = nn.Sequential()
        # [B, 100, 1, 90] -> [B, 200, 1, 90]
        self.block4.add_module('conv5', nn.Conv2d(100, 200, (1, 10), bias=False))
        self.block4.add_module('norm4', nn.BatchNorm2d(200))
        self.block4.add_module('act4', choose_act_func(act_func))
        # [B, 200, 1, 90] -> [B, 200, 1, 43]
        self.block4.add_module('pool4', nn.MaxPool2d((1, 3), stride=(1, 3)))
        self.block4.add_module('drop4', nn.Dropout(p=0.5))

        dummy = torch.zeros(1, 1, num_channel, T)
        with torch.no_grad():
            out = self.block4(self.block3(self.block2(self.block1(dummy))))
            linear_in = out.view(1, -1).shape[1]
        print(linear_in)

        self.classify = nn.Sequential(
            nn.Linear(linear_in, num_class)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        res = x.view(x.size(0), -1)  # [B, 200, 1, 43] -> [B, 200 * 43]
        out = self.classify(res)
        return out