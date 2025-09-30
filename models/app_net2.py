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

import math
import torch.nn.functional as F

# 把当前文件所在文件夹的父文件夹路径加入到PYTHONPATH
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
# from models.base_model import BaseModel
from models.Base_Model import BaseModel


class PositionalEncoding1D(nn.Module):
    """(B, L, C) 的 1D 序列加位置编码"""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)                    # (max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div) if d_model % 2 == 0 else torch.cos(pos * div[:-1])
        self.register_buffer('pe', pe)                        # 不随反向传播更新

    def forward(self, x):
        # x: (B, L, C)
        return x + self.pe[:x.size(1), :]

class LightTransformerEncoder(nn.Module):
    def __init__(self, d_model=64, nhead=4, num_layers=2,
                 dim_feedforward=128, dropout=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True                  # 输入 (B, L, C)
        )
        self.layers = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x, mask=None):
        # x: (B, L, C)
        return self.layers(x, src_key_padding_mask=mask)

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
        # self.bidirectional = bidirectional
        # self.hidden_size = hidden_size
        # self.num_layers = num_layers
        # self.lstm = nn.LSTM(input_size, hidden_size, num_layers = num_layers, bidirectional=bidirectional, batch_first=True)
        # self.fc0 = nn.Linear(hidden_size, num_classes)
        # self.fc1 = nn.Linear(hidden_size * 2, num_classes)

        # self.cnn_feature = nn.Sequential(
        #     # 卷积层1
        #     nn.Conv1d(kernel_size=25, in_channels=1, out_channels=32, stride=1, padding=12),  # (1,1024)->(32,1024)
        #     nn.BatchNorm1d(32),  # 加上BN的结果
        #     nn.ReLU(),
        #     nn.MaxPool1d(kernel_size=3, stride=3, padding=1),  # (32,1024)->(32,342)

        #     # 卷积层2
        #     nn.Conv1d(kernel_size=25, in_channels=32, out_channels=64, stride=1, padding=12),  # (32,342)->(64,342)
        #     nn.BatchNorm1d(64),
        #     nn.ReLU(),
        #     nn.MaxPool1d(kernel_size=3, stride=3, padding=1),  # (64,342)->(64,114)
        # )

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

        # self.cnn = nn.Sequential(
        #     self.cnn_feature,
        #     self.cnn_classifier,
        # )

        # self.rnn = nn.Sequential(
        #     # (batch_size, seq_len, input_size)
        #     nn.LSTM(input_size, hidden_size, num_layers, bidirectional=bidirectional, batch_first=True),
        # )
        # self.classifier_bi = nn.Sequential(
        #     nn.Linear(in_features=1024 + hidden_size * 2, out_features=1024),
        #     nn.Dropout(p=0.7),
        #     nn.Linear(in_features=1024, out_features=num_classes)
        # )

        # self.classifier = nn.Sequential(
        #     nn.Linear(in_features=1024 + hidden_size, out_features=1024),
        #     nn.Dropout(p=0.7),
        #     nn.Linear(in_features=1024, out_features=num_classes)
        # )


        # ---------- 轻量 Transformer ----------
        d_trans = 64
        self.proj = nn.Linear(input_size, d_trans)  # 映射到 64
        self.pos_enc = PositionalEncoding1D(d_trans)
        self.transformer = LightTransformerEncoder(d_model=d_trans, nhead=4,
                                                   num_layers=2, dim_feedforward=128)
        self.global_pool = nn.AdaptiveAvgPool1d(1)  # (B,d_trans,L)→(B,d_trans,1)

        # ---------- 融合 + 分类器 ----------
        fusion_dim = 1024 + d_trans
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 1024),
            nn.Dropout(0.7),
            nn.Linear(1024, num_classes)
        )

    # def forward(self, x_payload, x_sequence,x_sta):
    #     x_payload, x_sequence, x_sta = self.data_trans(x_payload, x_sequence, x_sta)
    #     x_payload = self.cnn(x_payload)
    #     x_sequence = self.rnn(x_sequence)
    #     x_sequence = x_sequence[0][:, -1, :]
    #     x = torch.cat((x_payload, x_sequence), 1)
    #     if self.bidirectional == True:
    #         x = self.classifier_bi(x)
    #     else:
    #         x = self.classifier(x)
    #     return x,None

    def forward(self, x_payload, x_sequence, x_sta):
        x_payload, x_sequence, x_sta = self.data_trans(x_payload, x_sequence, x_sta)

        # ---- CNN 分支 ----
        cnn_feat = self.cnn_feature(x_payload)          # (B,64,L/9)
        cnn_feat = self.cnn_classifier(cnn_feat)        # (B,1024)

        # ---- Transformer 分支 ----
        seq = self.proj(x_sequence)                     # (B,L,d_trans)
        seq = self.pos_enc(seq)                         # 加位置编码
        seq = self.transformer(seq)                     # (B,L,d_trans)
        seq = seq.transpose(1, 2)                       # (B,d_trans,L)
        seq = self.global_pool(seq).squeeze(-1)         # (B,d_trans)

        # ---- 融合 & 分类 ----
        x = torch.cat((cnn_feat, seq), dim=1)           # (B,1088)
        logits = self.classifier(x)
        return logits, None  # 保持接口一致

    def data_trans(self, x_payload, x_sequence, x_sta):
        # 预留接口，可在此做归一化、降采样等
        return x_payload, x_sequence, x_sta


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
        # checkpoint = torch.load(model_path, map_location='cpu')
        # model.load_state_dict(checkpoint['state_dict'])
    return model
