"""One-time export on the developer machine; never train on the free server."""
from detection import PRETRAINED


def main():
    from ultralytics import YOLO
    if not PRETRAINED.is_file():
        raise SystemExit('Run python setup_model.py first.')
    model = YOLO(str(PRETRAINED))
    output = model.export(format='onnx', imgsz=640, batch=1, dynamic=False,
                          simplify=False, opset=17, nms=False, device='cpu')
    print('Exported pretrained detection model:', output)


if __name__ == '__main__':
    main()
