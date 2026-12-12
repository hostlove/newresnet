import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, ResNet34_Weights


HEAD_KINDS = ("softmax", "ordinal")


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channel, out_channel, stride=1, downsample=None, **kwargs):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=out_channel,
                               kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channel)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel,
                               kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channel)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    """
    注意：原论文中，在虚线残差结构的主分支上，第一个1x1卷积层的步距是2，第二个3x3卷积层步距是1。
    但在pytorch官方实现过程中是第一个1x1卷积层的步距是1，第二个3x3卷积层步距是2，
    这么做的好处是能够在top1上提升大概0.5%的准确率。
    可参考Resnet v1.5 https://ngc.nvidia.com/catalog/model-scripts/nvidia:resnet_50_v1_5_for_pytorch
    """
    expansion = 4

    def __init__(self, in_channel, out_channel, stride=1, downsample=None,
                 groups=1, width_per_group=64):
        super(Bottleneck, self).__init__()

        width = int(out_channel * (width_per_group / 64.)) * groups

        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=width,
                               kernel_size=1, stride=1, bias=False)  # squeeze channels
        self.bn1 = nn.BatchNorm2d(width)
        # -----------------------------------------
        self.conv2 = nn.Conv2d(in_channels=width, out_channels=width, groups=groups,
                               kernel_size=3, stride=stride, bias=False, padding=1)
        self.bn2 = nn.BatchNorm2d(width)
        # -----------------------------------------
        self.conv3 = nn.Conv2d(in_channels=width, out_channels=out_channel*self.expansion,
                               kernel_size=1, stride=1, bias=False)  # unsqueeze channels
        self.bn3 = nn.BatchNorm2d(out_channel*self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Module):

    def __init__(self,
                 block,
                 blocks_num,
                 num_classes=1000,
                 include_top=True,
                 groups=1,
                 width_per_group=64):
        super(ResNet, self).__init__()
        self.include_top = include_top
        self.in_channel = 64

        self.groups = groups
        self.width_per_group = width_per_group

        self.conv1 = nn.Conv2d(3, self.in_channel, kernel_size=7, stride=2,
                               padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_channel)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, blocks_num[0])
        self.layer2 = self._make_layer(block, 128, blocks_num[1], stride=2)
        self.layer3 = self._make_layer(block, 256, blocks_num[2], stride=2)
        self.layer4 = self._make_layer(block, 512, blocks_num[3], stride=2)
        if self.include_top:
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # output size = (1, 1)
            self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def _make_layer(self, block, channel, block_num, stride=1):
        downsample = None
        if stride != 1 or self.in_channel != channel * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channel, channel * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(channel * block.expansion))

        layers = []
        layers.append(block(self.in_channel,
                            channel,
                            downsample=downsample,
                            stride=stride,
                            groups=self.groups,
                            width_per_group=self.width_per_group))
        self.in_channel = channel * block.expansion

        for _ in range(1, block_num):
            layers.append(block(self.in_channel,
                                channel,
                                groups=self.groups,
                                width_per_group=self.width_per_group))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        if self.include_top:
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.fc(x)

        return x


def resnet18(num_classes=1000, include_top=True):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, include_top=include_top)


def resnet34(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnet34-333f7ec4.pth
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes, include_top=include_top)


def resnet50(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnet50-19c8e357.pth
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes, include_top=include_top)


def resnet101(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnet101-5d3b4d8f.pth
    return ResNet(Bottleneck, [3, 4, 23, 3], num_classes=num_classes, include_top=include_top)


def resnext50_32x4d(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnext50_32x4d-7cdf4587.pth
    groups = 32
    width_per_group = 4
    return ResNet(Bottleneck, [3, 4, 6, 3],
                  num_classes=num_classes,
                  include_top=include_top,
                  groups=groups,
                  width_per_group=width_per_group)


def resnext101_32x8d(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnext101_32x8d-8ba56ff5.pth
    groups = 32
    width_per_group = 8
    return ResNet(Bottleneck, [3, 4, 23, 3],
                  num_classes=num_classes,
                  include_top=include_top,
                  groups=groups,
                  width_per_group=width_per_group)


def _initialize_backbone(backbone, weights, pretrained, weights_path):
    if weights_path is not None:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        backbone.load_state_dict(state, strict=True)
    elif pretrained:
        backbone.load_state_dict(weights.get_state_dict(progress=True, check_hash=True), strict=True)
    features = backbone.fc.in_features
    backbone.fc = nn.Identity()
    return features


def ordered_cumsum(values):
    """Compute the short prefix sums used by the thresholds and class CDF."""
    if values.shape[-1] == 0:
        return values
    if not (values.is_cuda and torch.are_deterministic_algorithms_enabled()):
        return values.cumsum(dim=-1)
    # torch.cumsum on CUDA floats can raise under use_deterministic_algorithms.
    first, *rest = values.unbind(dim=-1)
    sums = [first]
    for value in rest:
        sums.append(sums[-1] + value)
    return torch.stack(sums, dim=-1)


class OrdinalHead(nn.Module):
    """Subtract shared ordered thresholds from one learned severity score."""

    MIN_GAP = 1e-4

    def __init__(self, in_features, num_classes):
        super().__init__()
        if num_classes < 2:
            raise ValueError("ordinal classification requires at least two grades")
        self.score = nn.Linear(in_features, 1, bias=False)
        self.first_threshold = nn.Parameter(torch.tensor(-(num_classes - 2) / 2))
        initial_gap = math.log(math.expm1(1.0 - self.MIN_GAP))
        self.raw_threshold_gaps = nn.Parameter(torch.full((num_classes - 2,), initial_gap))

    def thresholds(self):
        first = self.first_threshold.float().reshape(1)
        gaps = F.softplus(self.raw_threshold_gaps.float()) + self.MIN_GAP
        return torch.cat((first, first + ordered_cumsum(gaps)))

    def forward(self, features):
        severity = self.score(features).float()
        return severity - self.thresholds()


def _classification_head(feature_dim, num_classes, head_kind):
    return nn.Sequential(
        nn.LayerNorm(feature_dim), nn.Linear(feature_dim, 256), nn.GELU(),
        nn.Dropout(0.30),
        OrdinalHead(256, num_classes) if head_kind == "ordinal" else nn.Linear(256, num_classes),
    )


class SingleResNetClassifier(nn.Module):
    """Use the same three-channel ResNet34 and grading head for all four input ablations."""

    def __init__(self, num_classes=4, *, pretrained=False, weights=None, head_kind="ordinal"):
        super().__init__()
        if head_kind not in HEAD_KINDS:
            raise ValueError(f"unsupported classification head: {head_kind}")
        self.head_kind = head_kind
        self.backbone = resnet34()
        features = _initialize_backbone(self.backbone, ResNet34_Weights.DEFAULT, pretrained, weights)
        self.classifier = _classification_head(features, num_classes, head_kind)

    @property
    def backbones(self):
        return (self.backbone,)

    def configure_fine_tuning(self, *, last_block_only):
        self.backbone.requires_grad_(not last_block_only)
        self.backbone.layer4[-1].requires_grad_(True)
        self.classifier.requires_grad_(True)

    def forward(self, image):
        return self.classifier(self.backbone(image))


class DualResNetClassifier(nn.Module):
    """Fuse full-image RGB features with aligned local RGB and mask features."""

    def __init__(self, num_classes=4, *, pretrained=False, global_weights=None, local_weights=None,
                 head_kind="softmax"):
        super().__init__()
        if head_kind not in HEAD_KINDS:
            raise ValueError(f"unsupported classification head: {head_kind}")
        self.head_kind = head_kind
        self.global_backbone = resnet34()
        self.local_backbone = resnet18()
        global_dim = _initialize_backbone(self.global_backbone, ResNet34_Weights.DEFAULT, pretrained, global_weights)
        local_dim = _initialize_backbone(self.local_backbone, ResNet18_Weights.DEFAULT, pretrained, local_weights)

        rgb_conv = self.local_backbone.conv1
        mask_conv = nn.Conv2d(4, rgb_conv.out_channels, rgb_conv.kernel_size, stride=rgb_conv.stride,
                              padding=rgb_conv.padding, bias=False)
        # Start with the pretrained RGB response and learn the mask channel during fine-tuning.
        with torch.no_grad():
            mask_conv.weight[:, :3].copy_(rgb_conv.weight)
            mask_conv.weight[:, 3:].zero_()
        self.local_backbone.conv1 = mask_conv

        self.classifier = _classification_head(global_dim + local_dim, num_classes, head_kind)

    @property
    def backbones(self):
        return (self.global_backbone, self.local_backbone)

    def configure_fine_tuning(self, *, last_block_only):
        self.requires_grad_(not last_block_only)
        if last_block_only:
            # The local input stem must remain trainable to learn the added mask channel.
            for module in (self.global_backbone.layer4[-1], self.local_backbone.layer4[-1],
                           self.local_backbone.conv1, self.classifier):
                module.requires_grad_(True)

    def forward(self, global_image, local_image):
        global_features = self.global_backbone(global_image)
        local_features = self.local_backbone(local_image)
        return self.classifier(torch.cat((global_features, local_features), dim=1))
