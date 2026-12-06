"""Explicit, one-time download of official nano detection weights."""
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen
from detection import PRETRAINED


def main():
    if PRETRAINED.exists():
        print(f'Already present: {PRETRAINED}. Remove it manually to download again.')
        return
    PRETRAINED.parent.mkdir(parents=True, exist_ok=True)
    url = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt'
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'yolo11n.pt'
        with urlopen(url, timeout=120) as response, path.open('wb') as output:
            shutil.copyfileobj(response, output)
        from ultralytics import YOLO
        YOLO(str(path), task='detect')
        shutil.copy2(path, PRETRAINED)
    print(f'Ready: {PRETRAINED}')


if __name__ == '__main__':
    main()
