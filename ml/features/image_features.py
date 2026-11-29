"""V2-2 视觉特征：ResNet18 ImageNet embedding（冻结骨干，线性探针用）。"""
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / "data" / "torch_cache"))

_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_backbone = None


def _get_backbone():
    global _backbone
    if _backbone is None:
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        net.fc = torch.nn.Identity()
        net.eval()
        _backbone = net
    return _backbone


@torch.no_grad()
def extract_embeddings(paths, batch_size=16):
    net = _get_backbone()
    feats = []
    for i in range(0, len(paths), batch_size):
        batch = torch.stack([_TF(Image.open(p).convert("RGB")) for p in paths[i:i + batch_size]])
        feats.append(net(batch).numpy())
    return np.concatenate(feats, axis=0).astype(np.float32)