"""Download a labelled Animals-90 mirror; keep images outside version control."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import io
import json
import time
import requests
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent
DEST = ROOT / 'datasets/animals90'
REPO = 'lucabaggi/animal-wildlife'
FILES = ['train-00000-of-00002.parquet', 'train-00001-of-00002.parquet', 'test-00000-of-00001.parquet']
SIZES = dict(zip(FILES, [264919633, 291088793, 140261875]))


def download(name):
    path = DEST / name
    if path.is_file():
        return path
    url = f'https://huggingface.co/datasets/{REPO}/resolve/main/data/{name}?download=true'
    temporary = path.with_suffix('.part')
    print('Downloading/resuming', name, flush=True)
    failures = 0
    while (temporary.stat().st_size if temporary.exists() else 0) < SIZES[name]:
        offset = temporary.stat().st_size if temporary.exists() else 0
        end = min(offset + 8 * 1024 * 1024 - 1, SIZES[name] - 1)
        try:
            with requests.get(url, headers={'Range': f'bytes={offset}-{end}', 'Accept-Encoding': 'identity'}, stream=True, timeout=120) as response:
                response.raise_for_status()
                if response.status_code != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                    raise RuntimeError('Dataset mirror did not honor the requested byte range.')
                with temporary.open('ab') as out:
                    for chunk in response.iter_content(1024 * 1024): out.write(chunk)
            failures = 0
            print(name, temporary.stat().st_size, '/', SIZES[name], flush=True)
        except requests.RequestException as exc:
            failures += 1
            if failures >= 8: raise
            print('Retrying interrupted download:', name, type(exc).__name__, flush=True)
            time.sleep(min(2 * failures, 10))
    assert temporary.stat().st_size == SIZES[name]
    temporary.replace(path)
    print('Downloaded', name, path.stat().st_size, 'bytes', flush=True)
    return path


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    source = DEST / 'SOURCE_README.md'
    if source.exists():
        text = source.read_text(encoding='utf-8')
    else:
        response = requests.get(f'https://huggingface.co/datasets/{REPO}/raw/main/README.md', timeout=60)
        response.raise_for_status()
        text = response.text
        source.write_text(text, encoding='utf-8')
    meta = yaml.safe_load(text.split('---')[1])
    mapping = meta['dataset_info']['features'][1]['dtype']['class_label']['names']
    names = [mapping[str(i)] for i in range(len(mapping))]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, FILES))
    import polars as pl
    records, fingerprints, excluded = [], set(), []
    # Preserve the public test split; eliminate exact decoded duplicates from
    # later training files before making a validation split in the trainer.
    for file in [FILES[2], FILES[0], FILES[1]]:
        frame = pl.read_parquet(DEST / file)
        print('Reading', file, frame.height, 'labelled rows', flush=True)
        for index, row in enumerate(frame.iter_rows(named=True)):
            try:
                data = row['image']['bytes']
                with Image.open(io.BytesIO(data)) as image:
                    image = image.convert('RGB')
                    image.thumbnail((768, 768))
                    digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                    if digest in fingerprints:
                        excluded.append({'file': file, 'row': index, 'reason': 'duplicate decoded image'})
                        continue
                    fingerprints.add(digest)
                    split = 'test' if file.startswith('test') else 'train'
                    path = DEST / 'images' / split / names[row['label']] / f'{digest}.jpg'
                    path.parent.mkdir(parents=True, exist_ok=True)
                    image.save(path, 'JPEG', quality=95)
                records.append({'path': str(path.relative_to(ROOT)), 'class_id': row['label'], 'split': split, 'sha256': digest})
            except (OSError, ValueError, KeyError) as exc:
                excluded.append({'file': file, 'row': index, 'reason': str(exc)})
        del frame
    manifest = {'source': f'https://huggingface.co/datasets/{REPO}', 'names': names,
                'records': records, 'excluded': excluded}
    (DEST / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Prepared', len(records), 'images in', len(names), 'classes;', len(excluded), 'excluded', flush=True)


if __name__ == '__main__':
    main()
