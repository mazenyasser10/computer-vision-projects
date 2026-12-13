"""Classifiers.

* ``smallcnn``: a compact VGG-style CNN for 32x32 inputs. Trains on a laptop CPU
  in minutes.
* ``resnet18``: torchvision ResNet-18 adapted to 1-channel 32x32 input. With
  ``pretrained=True`` it starts from ImageNet weights (classic transfer learning);
  the grey input is handled by summing the RGB filters of the first conv.
"""
import torch
import torch.nn as nn

from .labels import NUM_CLASSES


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(_block(1, 32), _block(32, 64), _block(64, 128))  # 32->4
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 4 * 4, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def resnet18(num_classes=NUM_CLASSES, pretrained=False):
    from torchvision.models import ResNet18_Weights, resnet18 as tv_resnet18

    m = tv_resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    w = m.conv1.weight.detach().sum(1, keepdim=True)
    # 32x32 inputs: 3x3 stride-1 stem and no max-pool, otherwise the map collapses to 1x1 too early.
    m.conv1 = nn.Conv2d(1, 64, 3, 1, 1, bias=False)
    if pretrained:
        with torch.no_grad():
            m.conv1.weight.copy_(w[:, :, 2:5, 2:5])  # centre of the 7x7 ImageNet filters
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def build(arch, pretrained=False):
    if arch == "smallcnn":
        return SmallCNN()
    if arch == "resnet18":
        return resnet18(pretrained=pretrained)
    raise ValueError(arch)


def save(model, arch, path, **meta):
    torch.save({"arch": arch, "state_dict": model.state_dict(), **meta}, path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build(ck["arch"])
    m.load_state_dict(ck["state_dict"])
    return m.eval().to(device), ck
