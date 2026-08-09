import torch
import torch.nn as nn
from numpy import pi


def gra(input):
    t = torch.linspace(0, 2 * pi, 1000).cuda()
    return (input - torch.roll(input, 1)) / (t - torch.roll(t, 1))


def fisher_loss(input):
    # print(input.shape)
    N = input.shape[0]
    sum = 0
    for i in range(N):
        gra1 = gra(input[i, :])
        gra2 = gra(gra1)
        n1 = 1.0 / (input[i, :] + 400)[2:]
        n2 = 1.0 / 8 / pi / ((input[i, :] + 400) ** 2)[2:]
        n3 = 1.0 / 8 / pi / (input[i, :] + 400)[2:]
        y = (n1 - n2) * gra1[2:] ** 2 + n3 * gra2[2:]
        sum = y.sum() + sum
    z = sum
    return z.sum()


class DoubleWellLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, D0, D1, D2, D3):

        def double_well(x):
            return 4 * (x - 0.5) ** 4 - 2 * (x - 0.5) ** 2

        loss_D0 = double_well(D0)
        loss_D1 = double_well(D1)
        loss_D2 = double_well(D2)
        loss_D3 = double_well(D3)

        total_loss = loss_D0 + loss_D1 + loss_D2 + loss_D3

        return total_loss.sum()


class FirstOrderDifferenceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, D0, D1, D2, D3):
        def calculate_1st(T):
            diff = torch.abs(T[1:] - T[:-1])
            sum_diff = torch.sum(diff)

            return sum_diff

        D0_1st = calculate_1st(D0)
        D1_1st = calculate_1st(D1)
        D2_1st = calculate_1st(D2)
        D3_1st = calculate_1st(D3)

        total_1st = D0_1st + D1_1st + D2_1st + D3_1st

        return total_1st
 
