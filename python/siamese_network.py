"""PyTorch Siamese Network architecture with Contrastive Loss and Triplet Loss
for metric-learning face verification & recognition.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FaceEmbeddingNet(nn.Module):
    """Lightweight CNN backbone mapping a 112x112 RGB face crop to an L2-normalized 128-D embedding."""

    def __init__(self, embedding_dim: int = 128) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(256, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.projection(self.features(x))
        return F.normalize(emb, p=2, dim=1)


class SiameseFaceNetwork(nn.Module):
    """Weight-sharing Siamese encoder comparing two face crops on the unit hypersphere."""

    def __init__(self, embedding_dim: int = 128) -> None:
        super().__init__()
        self.encoder = FaceEmbeddingNet(embedding_dim=embedding_dim)

    def forward(self, img_a: torch.Tensor, img_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(img_a), self.encoder(img_b)

    @torch.no_grad()
    def cosine_similarity(self, img_a: torch.Tensor, img_b: torch.Tensor) -> torch.Tensor:
        emb_a, emb_b = self.forward(img_a, img_b)
        return F.cosine_similarity(emb_a, emb_b, dim=1)


class ContrastiveLoss(nn.Module):
    """Contrastive loss for Siamese pairs (label=1 same identity, label=0 different)."""

    def __init__(self, margin: float = 1.0) -> None:
        super().__init__()
        self.margin = margin

    def forward(self, emb_a: torch.Tensor, emb_b: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        dist = F.pairwise_distance(emb_a, emb_b, p=2)
        pos_loss = label * dist.pow(2)
        neg_loss = (1.0 - label) * F.relu(self.margin - dist).pow(2)
        return (pos_loss + neg_loss).mean()


class TripletMarginCosineLoss(nn.Module):
    """Triplet loss pulling anchor closer to positive than negative by margin."""

    def __init__(self, margin: float = 0.25) -> None:
        super().__init__()
        self.margin = margin

    def forward(
        self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor
    ) -> torch.Tensor:
        d_pos = 1.0 - F.cosine_similarity(anchor, positive, dim=1)
        d_neg = 1.0 - F.cosine_similarity(anchor, negative, dim=1)
        return F.relu(d_pos - d_neg + self.margin).mean()


if __name__ == "__main__":
    model = SiameseFaceNetwork(embedding_dim=128)
    a = torch.randn(4, 3, 112, 112)
    b = torch.randn(4, 3, 112, 112)
    emb_a, emb_b = model(a, b)
    sim = F.cosine_similarity(emb_a, emb_b, dim=1)
    print(f"Output embedding shape: {tuple(emb_a.shape)} | Cosine sample: {sim.tolist()}")
