"""Explicit one-time download of official torchvision verifier weights."""
from pathlib import Path
import torch
from torchvision.models import MobileNet_V3_Small_Weights
from verification import WEIGHTS

if __name__ == '__main__':
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    if not WEIGHTS.exists():
        torch.hub.download_url_to_file(MobileNet_V3_Small_Weights.DEFAULT.url, str(WEIGHTS))
    print('Secondary classifier weights ready:', WEIGHTS)
