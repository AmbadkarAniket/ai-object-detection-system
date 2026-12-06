"""Build a tiny labelled person dataset from COCO128 solely to test execution.
This is not suitable for selecting a deployed model or reporting accuracy.
"""
import shutil
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / 'tests/assets/coco128'
target = ROOT / 'tests/assets/training_smoke'
annotations = []
for label in sorted((source / 'labels/train2017').glob('*.txt')):
    person_lines = [line for line in label.read_text().splitlines() if line.split() and line.split()[0] == '0']
    if person_lines:
        annotations.append((label, person_lines))
for index, (label, lines) in enumerate(annotations[:6]):
    split = ('train', 'val', 'test')[index // 2]
    image_dir, label_dir = target / split / 'images', target / split / 'labels'
    image_dir.mkdir(parents=True, exist_ok=True); label_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / 'images/train2017' / (label.stem + '.jpg'), image_dir)
    (label_dir / label.name).write_text('\n'.join(lines))
(target / 'data.yaml').write_text(yaml.safe_dump({'path': str(target), 'train': 'train/images', 'val': 'val/images', 'test': 'test/images', 'names': ['person']}))
print(target / 'data.yaml')
