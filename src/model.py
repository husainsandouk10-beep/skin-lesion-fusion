"""Multimodal DenseNet-121 + Clinical MLP model built strictly from config.yaml."""

import torch
import torch.nn as nn
from torchvision import models


class DenseNetFusion(nn.Module):
    """Late-fusion DenseNet-121 image encoder + 2-layer clinical MLP."""

    def __init__(self, n_clin: int, model_cfg: dict):
        super().__init__()
        weights_name = model_cfg["pretrained_weights"]
        # None = random initial weights (ablation A3)
        weights_enum = getattr(models.DenseNet121_Weights, weights_name) if weights_name else None
        net = models.densenet121(weights=weights_enum)

        cnn_in = int(model_cfg["cnn_in_features"])
        cnn_emb = int(model_cfg["cnn_embed_dim"])
        cnn_drop = float(model_cfg["cnn_dropout"])
        mlp_hid = int(model_cfg["mlp_hidden_dim"])
        mlp_out = int(model_cfg["mlp_out_dim"])
        n_classes = int(model_cfg["n_classes"])

        net.classifier = nn.Sequential(
            nn.Linear(cnn_in, cnn_emb),
            nn.ReLU(),
            nn.Dropout(cnn_drop),
        )
        self.cnn = net
        self.mlp = nn.Sequential(
            nn.Linear(n_clin, mlp_hid),
            nn.ReLU(),
            nn.Linear(mlp_hid, mlp_out),
            nn.ReLU(),
        )
        self.head = nn.Linear(cnn_emb + mlp_out, n_classes)

    def forward(self, img: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.cnn(img), self.mlp(tab)], dim=1))
