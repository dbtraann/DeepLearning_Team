"""Tạo mô hình theo tên trong file cấu hình."""
import torch.nn as nn

from models.simple_cnn import SimpleCNN


def build_model(name, num_classes=37, pretrained=False, freeze_backbone=False):
    if name == 'simple_cnn':
        return SimpleCNN(num_classes)
    if name == 'resnet18':
        from torchvision.models import resnet18, ResNet18_Weights
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        if freeze_backbone:                        # E4: đóng băng backbone, chỉ train lớp FC
            for p in model.parameters():
                p.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, num_classes)   # lớp FC mới luôn được train
        return model
    if name == 'efficientnet_b0':
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    raise ValueError(f'Không có mô hình {name}')


def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
