"""SimpleCNN huấn luyện từ đầu (baseline E1).

4 khối Conv3x3 - BatchNorm - ReLU - MaxPool (32, 64, 128, 256 kênh)
-> Global Average Pooling -> Dropout 0.5 -> FC 37 lớp.
Input: tensor (B, 3, 224, 224) -> Output: (B, 37) logit.
"""
import torch.nn as nn


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),                       # giảm kích thước còn một nửa
    )


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=37, channels=(32, 64, 128, 256), dropout=0.5):
        super().__init__()
        layers, c_in = [], 3
        for c_out in channels:
            layers.append(conv_block(c_in, c_out))
            c_in = c_out
        self.features = nn.Sequential(*layers)       # 224 -> 112 -> 56 -> 28 -> 14
        self.pool = nn.AdaptiveAvgPool2d(1)          # Global Average Pooling: (B, 256, 14, 14) -> (B, 256, 1, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c_in, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))
