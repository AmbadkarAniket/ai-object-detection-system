"""Compare identical class vocabularies on an untouched held-out test split."""
import argparse
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from dataset import write_validated
from detection import ROOT, PRETRAINED, CUSTOM, APPROVAL, fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=str(ROOT / 'training/data.yaml'))
    parser.add_argument('--custom', required=True, help='Path to trained best.pt')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--device', default=None)
    parser.add_argument('--min-map', type=float, default=0.40)
    parser.add_argument('--min-precision', type=float, default=0.50)
    parser.add_argument('--min-recall', type=float, default=0.50)
    parser.add_argument('--deploy', action='store_true', help='Copy custom weights only after passing the policy')
    args = parser.parse_args()
    if any(not 0 <= x <= 1 for x in (args.min_map, args.min_precision, args.min_recall)):
        parser.error('Metric thresholds must be between zero and one.')
    custom = Path(args.custom).resolve()
    if not PRETRAINED.is_file() or not custom.is_file():
        parser.error('Both pretrained and custom weights must exist.')
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import YAML
    device = args.device or ('0' if torch.cuda.is_available() else 'cpu')
    output = ROOT / 'results/evaluation' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True)
    data, counts, dataset_hash = write_validated(args.data, output / 'data.yaml')
    models = {'pretrained': YOLO(str(PRETRAINED)), 'custom': YOLO(str(custom))}
    # Ultralytics validation uses numeric IDs. Remap labels separately for each
    # model so a custom class order/subset is compared fairly with COCO IDs.
    report = {'dataset_sha256': dataset_hash, 'split_counts': counts, 'split': 'test',
              'custom_sha256': fingerprint(custom), 'pretrained_sha256': fingerprint(PRETRAINED),
              'thresholds': {'mAP50-95': args.min_map, 'precision': args.min_precision, 'recall': args.min_recall},
              'metrics': {}}
    for key, model in models.items():
        vocabulary = {name: int(i) for i, name in model.names.items()}
        missing = set(data['names']) - set(vocabulary)
        if missing:
            raise ValueError(f'{key} cannot detect test classes {sorted(missing)}. Fair comparison requires classes supported by both models. No approval written.')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            images = root / 'images'
            labels = root / 'labels'
            images.mkdir()
            labels.mkdir()
            source = Path(data['path']) / data['test']
            for index, image in enumerate(sorted(p for p in source.rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})):
                shutil.copy2(image, images / f'{index}{image.suffix.lower()}')
                annotation = source.parent / 'labels' / image.relative_to(source).with_suffix('.txt')
                lines = []
                for line in annotation.read_text().splitlines():
                    if line.strip():
                        fields = line.split()
                        fields[0] = str(vocabulary[data['names'][int(float(fields[0]))]])
                        lines.append(' '.join(fields))
                (labels / f'{index}.txt').write_text('\n'.join(lines))
            config = root / 'data.yaml'
            YAML.save(config, {'path': str(root), 'train': 'images', 'val': 'images', 'test': 'images', 'names': model.names})
            metrics = model.val(data=str(config), split='test', imgsz=args.imgsz, batch=args.batch,
                                device=device, workers=0, plots=True, project=str(output), name=key)
            report['metrics'][key] = {'precision': float(metrics.box.mp), 'recall': float(metrics.box.mr),
                                      'mAP50': float(metrics.box.map50), 'mAP50-95': float(metrics.box.map)}
    baseline, candidate = report['metrics']['pretrained'], report['metrics']['custom']
    report['approved'] = (candidate['mAP50-95'] >= max(args.min_map, baseline['mAP50-95'])
                          and candidate['precision'] >= max(args.min_precision, baseline['precision'])
                          and candidate['recall'] >= max(args.min_recall, baseline['recall']))
    (output / 'comparison.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print('Confusion matrices and plots:', output)
    if args.deploy:
        if not report['approved']:
            raise ValueError('Custom model failed the evaluation policy; pretrained remains available.')
        CUSTOM.parent.mkdir(parents=True, exist_ok=True)
        if custom != CUSTOM.resolve():
            shutil.copy2(custom, CUSTOM)
        APPROVAL.write_text(json.dumps(report, indent=2))
        print('Custom model approved and available in the dashboard. Default remains pretrained.')


if __name__ == '__main__':
    main()
