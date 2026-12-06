"""Validate YOLO detection datasets before training or evaluation."""
import hashlib
import math
from pathlib import Path
import yaml
from PIL import Image


def validate_dataset(filename):
    config_path = Path(filename).resolve()
    data = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('data.yaml must contain a mapping.')
    names = data.get('names')
    if isinstance(names, dict):
        if set(names) != set(range(len(names))):
            raise ValueError('Class IDs must be consecutive integers starting at zero.')
        names = [names[i] for i in range(len(names))]
    if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError('Provide non-empty class names.')
    if len(set(names)) != len(names):
        raise ValueError('Class names must be unique.')
    root = Path(data.get('path', '.'))
    if not root.is_absolute():
        root = config_path.parent / root
    root = root.resolve()
    seen = set()
    digest = hashlib.sha256()
    digest.update(str(names).encode())
    counts = {}
    for split in ('train', 'val', 'test'):
        folder = root / data.get(split, '__missing__')
        if not folder.is_dir() or folder.name != 'images':
            raise ValueError(f'{split}: expected an existing .../{split}/images directory.')
        images = sorted(p for p in folder.rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
        if not images:
            raise ValueError(f'{split}: no images found.')
        boxes = 0
        for image in images:
            content = image.read_bytes()
            key = hashlib.sha256(content).hexdigest()
            if key in seen:
                raise ValueError(f'Duplicate image content across dataset: {image}')
            seen.add(key)
            digest.update(split.encode() + content)
            with Image.open(image) as check:
                check.verify()
            label = folder.parent / 'labels' / image.relative_to(folder).with_suffix('.txt')
            if not label.is_file():
                raise ValueError(f'Missing annotation: {label}. Use an empty file for a verified background image.')
            text = label.read_text(encoding='utf-8')
            digest.update(text.encode())
            for number, line in enumerate(text.splitlines(), 1):
                values = line.split()
                if not values:
                    continue
                try:
                    cls, x, y, w, h = map(float, values)
                    valid = (all(math.isfinite(v) for v in (cls, x, y, w, h))
                             and cls.is_integer() and 0 <= cls < len(names)
                             and 0 < w <= 1 and 0 < h <= 1
                             # YOLO exports round decimals; allow a millionth
                             # of an image at edges, not materially invalid boxes.
                             and -0.000001 <= x-w/2 <= x+w/2 <= 1.000001
                             and -0.000001 <= y-h/2 <= y+h/2 <= 1.000001)
                    if not valid:
                        raise ValueError()
                except ValueError as exc:
                    raise ValueError(f'Invalid box at {label}:{number}') from exc
                boxes += 1
        if boxes == 0:
            raise ValueError(f'{split}: at least one labelled object is required.')
        counts[split] = len(images)
    normalized = dict(path=str(root), train=data['train'], val=data['val'], test=data['test'], names=names)
    return normalized, counts, digest.hexdigest()


def write_validated(source, destination):
    data, counts, digest = validate_dataset(source)
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    Path(destination).write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')
    return data, counts, digest
