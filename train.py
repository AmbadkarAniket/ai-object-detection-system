import argparse
from pathlib import Path
from dataset import write_validated
from detection import PRETRAINED, ROOT


def main():
    parser = argparse.ArgumentParser(description='Fine-tune official pretrained YOLO nano weights.')
    parser.add_argument('--data', default=str(ROOT / 'training/data.yaml'))
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--device', default=None, help='cpu or CUDA device such as 0; default auto')
    args = parser.parse_args()
    if min(args.epochs, args.imgsz, args.batch) <= 0:
        parser.error('epochs, imgsz and batch must be positive.')
    if not PRETRAINED.is_file():
        parser.error('Run python setup_model.py first.')
    validated = ROOT / 'training/validated.yaml'
    _, counts, _ = write_validated(args.data, validated)
    print('Validated split image counts:', counts)
    import torch
    from ultralytics import YOLO
    device = args.device or ('0' if torch.cuda.is_available() else 'cpu')
    model = YOLO(str(PRETRAINED))
    model.train(data=str(validated), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=device, workers=0, project=str(ROOT / 'results/training'), name='custom',
                exist_ok=False, seed=42, deterministic=True, patience=15,
                fliplr=0.5, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, mosaic=1.0,
                close_mosaic=10, save=True, plots=True)
    print(f'Weights saved under {model.trainer.save_dir / "weights"}. Evaluate best.pt before deployment.')


if __name__ == '__main__':
    main()
