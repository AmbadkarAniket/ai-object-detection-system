# Third-party components

The optional secondary crop classifier uses official torchvision MobileNet V3
Small ImageNet-1K pretrained weights, downloaded separately by
`setup_verifier.py`. See the [torchvision model documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html).
This classifier supplies additional predictions, not guaranteed verification.

The pretrained YOLO11 nano weights were downloaded from the official
[Ultralytics assets release](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt).
The committed `weights/pretrained/yolo11n.onnx` is an ONNX export of those
weights, not a newly trained model. Export settings are in `export_onnx.py`.

Ultralytics code and model assets are offered under AGPL-3.0 or a separate
Ultralytics Enterprise license. This project does not purchase or include an
Enterprise license. Exporting weights to ONNX does not remove their license.
See [Ultralytics licensing](https://www.ultralytics.com/license) and the
included `licenses/Ultralytics-AGPL-3.0.txt` for the upstream license text.

Other dependencies retain their respective licenses, including Flask (BSD),
PyTorch (BSD-style), ONNX Runtime (MIT), OpenCV (Apache-2.0), NumPy (BSD),
and Pillow (HPND). Refer to their distributions for full notices.

The optional COCO test images and datasets are not included in this repository.
Their original image licenses remain applicable when downloaded separately.
