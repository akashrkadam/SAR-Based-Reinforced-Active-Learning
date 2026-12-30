
import torch
import torch.nn as nn

from torchvision.models import resnet18, ResNet18_Weights


class ResNet18SAR(nn.Module):

    def __init__(self, num_classes=3, dropout=0.4, pretrained=True):

        super().__init__()

        weights = (
            ResNet18_Weights.DEFAULT
            if pretrained
            else None
        )

        self.backbone = resnet18(weights=weights)

        # Replace original ImageNet classification layer.
        self.backbone.fc = nn.Identity()

        # ResNet-18 produces 512-dimensional features.
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )

        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

        self.backbone_frozen = False

        if pretrained:
            self.freeze_backbone()

    def freeze_backbone(self):

        for param in self.backbone.parameters():
            param.requires_grad = False

        self.backbone_frozen = True

    def unfreeze_layer4(self):

        # Keep earlier layers frozen.
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Fine-tune the final residual block.
        for param in self.backbone.layer4.parameters():
            param.requires_grad = True

        self.backbone_frozen = False

    def train(self, mode=True):

        super().train(mode)

        if self.backbone_frozen:
            self.backbone.eval()

        else:
            # Keep frozen feature-extraction layers in eval mode.
            self.backbone.conv1.eval()
            self.backbone.bn1.eval()
            self.backbone.layer1.eval()
            self.backbone.layer2.eval()
            self.backbone.layer3.eval()

            # Only the final residual block follows training mode.
            self.backbone.layer4.train(mode)

        return self

    def forward(self, x, return_features=False):

        # Existing SAR input: [B, 1, H, W]
        # ResNet input: [B, 3, H, W]
        x = x.repeat(1, 3, 1, 1)
        x = (x - self.imagenet_mean) / self.imagenet_std
        embeddings = self.backbone(x)

        logits = self.classifier(embeddings)

        if return_features:
            return logits, embeddings

        return logits
