"""Load only an evaluated animal-name head matching the pretrained backbone."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / 'weights/animals90/best.pt'
APPROVAL = ROOT / 'weights/animals90/approval.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_approved(base_weights):
    try:
        record = json.loads(APPROVAL.read_text())
        if not record.get('approved') or record['checkpoint_sha256'] != sha(CHECKPOINT) or record['base_sha256'] != sha(base_weights):
            return None
        import torch
        from torch import nn
        data = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
        names = data['names']
        if (not isinstance(names, list) or len(names) != 90
                or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != 90):
            return None
        mean, std = data['mean'], data['std']
        temperature, threshold = float(data['temperature']), float(data['threshold'])
        if (mean.shape != (1024,) or std.shape != mean.shape
                or not torch.isfinite(mean).all() or not torch.isfinite(std).all()
                or not (std > 0).all() or not math.isfinite(temperature)
                or temperature <= 0 or not 0 < threshold <= 1):
            return None
        model = nn.Linear(1024, len(names))
        model.load_state_dict(data['head']); model.eval()
        return {'model': model, 'names': names, 'mean': mean, 'std': std,
                'temperature': temperature, 'threshold': threshold}
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, AttributeError, EOFError):
        return None
