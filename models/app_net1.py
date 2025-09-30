# -*- coding: utf-8 -*-
# @Time : 2024/3/4 14:22
# @Author : XULu
# @Email : xulu_lili@163.com
# @File : app_net.py
"""
@Description: APP_Net模型
"""
import sys

import os

# 把当前文件所在文件夹的父文件夹路径加入到PYTHONPATH
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
# from models.base_model import BaseModel
from models.Base_Model import BaseModel


class Inception1D(nn.Module):
    """
    并行 3×1、5×1、7×1 卷积 + 1×1 压缩（1D 版 Inception）
    输入: (B, C_in, L)
    输出: (B, C_out, L)  尺寸不变，通道数 = C_out
    """
    def __init__(self, c_in, c_out, act=nn.ReLU):
        super().__init__()
        # 1×1 压缩分支
        self.branch1x1 = nn.Sequential(
            nn.Conv1d(c_in, c_out//4, kernel_size=1),
            nn.BatchNorm1d(c_out//4), act())

        # 3×1 分支
        self.branch3x1 = nn.Sequential(
            nn.Conv1d(c_in, c_out//4, kernel_size=1),          # 先压缩
            nn.BatchNorm1d(c_out//4), act(),
            nn.Conv1d(c_out//4, c_out//4, kernel_size=3, padding=1),
            nn.BatchNorm1d(c_out//4), act())

        # 5×1 分支
        self.branch5x1 = nn.Sequential(
            nn.Conv1d(c_in, c_out//4, kernel_size=1),
            nn.BatchNorm1d(c_out//4), act(),
            nn.Conv1d(c_out//4, c_out//4, kernel_size=5, padding=2),
            nn.BatchNorm1d(c_out//4), act())

        # 7×1 分支
        self.branch7x1 = nn.Sequential(
            nn.Conv1d(c_in, c_out//4, kernel_size=1),
            nn.BatchNorm1d(c_out//4), act(),
            nn.Conv1d(c_out//4, c_out//4, kernel_size=7, padding=3),
            nn.BatchNorm1d(c_out//4), act())

        # 如果通道数除不尽 4，用 1×1 再调整一次
        self.adjust = nn.Conv1d(c_out, c_out, kernel_size=1) if c_out % 4 else nn.Identity()

    def forward(self, x):
        x1 = self.branch1x1(x)
        x3 = self.branch3x1(x)
        x5 = self.branch5x1(x)
        x7 = self.branch7x1(x)
        out = torch.cat([x1, x3, x5, x7], dim=1)   # 通道维拼接
        return self.adjust(out)

class APP_Net(BaseModel):
    def __init__(self, input_size = 1, hidden_size = 256, num_layers = 2, bidirectional = True, num_classes=12):
        super(APP_Net, self).__init__()
        # rnn配置
        self.bidirectional = bidirectional
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers = num_layers, bidirectional=bidirectional, batch_first=True)
        self.fc0 = nn.Linear(hidden_size, num_classes)
        self.fc1 = nn.Linear(hidden_size * 2, num_classes)


        self.cnn_feature = nn.Sequential(
            # 第一层：1→32 通道，下采样 3×
            Inception1D(1, 32),
            nn.MaxPool1d(3, stride=3, padding=1),          # (B,32,L)→(B,32,L/3)

            # 第二层：32→64 通道，再下采样 3×
            Inception1D(32, 64),
            nn.MaxPool1d(3, stride=3, padding=1),          # (B,64,L/3)→(B,64,L/9)
        )
        # 全连接层
        self.cnn_classifier = nn.Sequential(
            # 64*114
            nn.Flatten(),
            nn.Linear(in_features=64 * 114, out_features=1024),  # 784:88*64, 1024:114*64, 4096:456*64
        )

        self.cnn = nn.Sequential(
            self.cnn_feature,
            self.cnn_classifier,
        )

        self.rnn = nn.Sequential(
            # (batch_size, seq_len, input_size)
            nn.LSTM(input_size, hidden_size, num_layers, bidirectional=bidirectional, batch_first=True),
        )
        self.classifier_bi = nn.Sequential(
            nn.Linear(in_features=1024 + hidden_size * 2, out_features=1024),
            nn.Dropout(p=0.7),
            nn.Linear(in_features=1024, out_features=num_classes)
        )

        self.classifier = nn.Sequential(
            nn.Linear(in_features=1024 + hidden_size, out_features=1024),
            nn.Dropout(p=0.7),
            nn.Linear(in_features=1024, out_features=num_classes)
        )

    def forward(self, x_payload, x_sequence,x_sta):
        x_payload, x_sequence, x_sta = self.data_trans(x_payload, x_sequence, x_sta)
        x_payload = self.cnn(x_payload)
        x_sequence = self.rnn(x_sequence)
        x_sequence = x_sequence[0][:, -1, :]
        x = torch.cat((x_payload, x_sequence), 1)
        if self.bidirectional == True:
            x = self.classifier_bi(x)
        else:
            x = self.classifier(x)
        return x,None

    def data_trans(self,x_payload, x_sequence,x_sta):
        return x_payload, x_sequence,x_sta


def app_net(model_path, pretrained=False, **kwargs):
    """
    CNN 1D model architecture

    Args:
        pretrained (bool): if True, returns a model pre-trained model
    """
    model = APP_Net(**kwargs)
    if pretrained:
        checkpoint = torch.load(model_path)
        model.load_state_dict(checkpoint['state_dict'])
    return model
