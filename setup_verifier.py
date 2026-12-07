"""Explicit one-time download of official torchvision verifier weights."""
from pathlib import Path
import torch
from torchvision.models import MobileNet_V3_Small_Weights, EfficientNet_V2_S_Weights
from verification import WEIGHTS
from pet_verification import WEIGHTS as PET_WEIGHTS

if __name__ == '__main__':
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    if not WEIGHTS.exists():
        torch.hub.download_url_to_file(MobileNet_V3_Small_Weights.DEFAULT.url, str(WEIGHTS))
    print('Secondary classifier weights ready:', WEIGHTS)
    if not PET_WEIGHTS.exists():
        torch.hub.download_url_to_file(EfficientNet_V2_S_Weights.DEFAULT.url, str(PET_WEIGHTS), hash_prefix='dd5fe13b')
    print('Pet classifier weights ready:', PET_WEIGHTS)
