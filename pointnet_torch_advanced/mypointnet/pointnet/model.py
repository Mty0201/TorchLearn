import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset,DataLoader
#import h5py
import glob
import os
import json
from tqdm import tqdm
import sys
import open3d as o3d
from tqdm import tqdm




class STN3d(nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.conv1 = nn.Conv1d(channel, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 9)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        batch_size = x.shape[0]
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))  # x.shape：[32, 1024, 2500]

        x = torch.max(x, -1, keepdim=True)[
            0]  # x.shape：[32, 1024, 1], keepdim=True，保持output后的维度与input维度一样，例如：input是三维，则output也是三维
        x = x.view(-1, 1024)

        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)

        # 不知道为什么要写这个
        iden = torch.eye(3).view(1, 9).repeat(batch_size, 1)
        if x.is_cuda:
            iden = iden.cuda()
        x = x + iden
        x = x.view(-1, 3, 3)

        return x


class STNkd(nn.Module):
    def __init__(self, channel=64):
        super().__init__()
        self.conv1 = nn.Conv1d(channel, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, channel * channel)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

        self.channel = channel

    def forward(self, x):
        batch_size = x.shape[0]
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))  # x.shape：[32, 1024, 2500]

        x = torch.max(x, -1, keepdim=True)[
            0]  # x.shape：[32, 1024, 1], keepdim=True，保持output后的维度与input维度一样，例如：input是三维，则output也是三维
        x = x.view(-1, 1024)

        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)

        # 不知道为什么要写这个
        iden = torch.eye(self.channel).view(1, self.channel * self.channel).repeat(batch_size, 1)
        if x.is_cuda:
            iden = iden.cuda()
        x = x + iden
        x = x.view(-1, self.channel, self.channel)

        return x


class PointNetEncoder(nn.Module):
    def __init__(self, global_feature=True, feature_transform=False, channel=3):
        '''
           global_feature：True，则进行分类
           feature_transform：True，则进行分割
        '''
        super().__init__()
        self.stn = STN3d(channel)  # 空间转换网络
        self.conv1 = nn.Conv1d(channel, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)

        self.global_feature = global_feature  # 全局特征
        self.feature_transform = feature_transform  # 是否对高维特征进行旋转变换标定
        if self.feature_transform:
            self.fstn = STNkd(64)

    def forward(self, x):  # x.shape：[32, 3, 2500]
        B, D, N = x.shape  # B：batch_size，D：dimension，N：number(点的数量)
        stn3 = self.stn(x)  # stn3.shape：[32, 3, 3]

        x = x.transpose(2, 1)  # x.shape：[32, 2500, 3]
        if D > 3:  # 若 维度 > 3
            feature = x[:, :, 3:]
            x = x[:, :, :3]
        x = torch.bmm(x,
                      stn3)  # x.shape：[32, 2500, 3]  stn3：[32, 3, 3]。 使用torch.bmm(t1, t2)，t1,t2必须都为3维，且第一维必须一样，其余两维按照矩阵乘法进行
        if D > 3:
            x = torch.cat([x, feature], dim=2)
        x = x.transpose(2, 1)  # x.shape：[32, 3, 2500]

        x = F.relu(self.bn1(self.conv1(x)))  # x.shape：[32, 64, 2500]

        if self.feature_transform:  # 是否对高维特征进行旋转
            stn64 = self.fstn(x)
            x = x.transpose(2, 1)  # x.shape：[32, 2500, 64]
            x = torch.bmm(x, stn64)
            x = x.transpose(2, 1)  # x.shape：[32, 64, 2500]
        else:
            stn64 = None

        point_feature = x  # 旋转过后的特征，point_feature.shape：[32, 64, 2500]

        x = F.relu(self.bn2(self.conv2(x)))  # x.shape：[32, 128, 2500]
        x = self.bn3(self.conv3(x))  # x.shape：[32, 1024, 2500]

        x = torch.max(x, dim=2)[0]  # x.shape：[32, 1024]

        x = x.view(-1, 1024)  # x.shape：[32, 1024]

        if self.global_feature:
            return x, stn3, stn64  # 返回：global feature, input transform, feature transform
        else:
            x = x.view(-1, 1024, 1).repeat(1, 1, N)  # x.shape：[32, 1024, 2500]
            compoud = torch.cat([point_feature, x], dim=1)  # compoud.shape：[32, 1088, 2500]
            return compoud, stn3, stn64  # 对应点云分割算法


def feature_transform_reguliarzer(trans):
    d = trans.shape[1]
    I = torch.eye(d)[None, :, :]  # [None, :, :]：None是为了增加1个维度，也可使用 torch.eye(d).unsqeeze(0)
    if trans.is_cuda:
        I = I.cuda()
    loss = torch.mean(torch.norm(torch.bmm(trans, trans.transpose(2, 1)), dim=(1, 2)))
    return loss


class Semantic_Segmentation(nn.Module):
    def __init__(self, num_class):  # num_class：类别个数。S3DIS有13个类别
        super().__init__()
        self.num_class = num_class
        self.point_encoder = PointNetEncoder(False, True, 9)
        self.conv1 = nn.Conv1d(1088, 512, 1)
        self.conv2 = nn.Conv1d(512, 256, 1)
        self.conv3 = nn.Conv1d(256, 128, 1)
        self.conv4 = nn.Conv1d(128, self.num_class, 1)
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        self.bn3 = nn.BatchNorm1d(128)

    def forward(self, x):
        batch_size = x.shape[0]  # x.shape：[32, 9, 2500]
        N = x.shape[2]
        x, stn3, stn64 = self.point_encoder(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.conv4(x)  # x.shape：[32, 13, 2500]
        x = x.transpose(2, 1).contiguous()  # contiguous()：将tensor地址变连续，否则x.view()会报错。 x.shape：[32, 2500, 13]
        x = F.log_softmax(x.view(-1, self.num_class), -1)  # x.view(-1, self.num_class)：[80000, 13]
        x = x.view(batch_size, N, self.num_class)

        return x, stn64


class Semantic_Segmentation_Loss(nn.Module):
    def __init__(self, mat_diff_loss_scale=0.001):
        super().__init__()
        self.mat_diff_loss_scale = mat_diff_loss_scale

    def forward(self, pred, target, stn64, weight):
        loss = F.nll_loss(pred, target, weight)
        mat_diff_loss = feature_transform_reguliarzer(stn64)

        total_loss = loss + mat_diff_loss * self.mat_diff_loss_scale

        return total_loss
