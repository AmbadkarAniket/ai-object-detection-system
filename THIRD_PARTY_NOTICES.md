# Third-party components

The optional secondary crop classifier uses official torchvision MobileNet V3
Small ImageNet-1K pretrained weights, downloaded separately by
`setup_verifier.py`. See the [torchvision model documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html).
This classifier supplies additional predictions, not guaranteed verification.

The optional cat/dog checker uses official torchvision EfficientNet V2 Small
ImageNet-1K weights from
https://download.pytorch.org/models/efficientnet_v2_s-dd5fe13b.pth.
It is an additional pretrained classifier, not newly trained on uploaded photos.
Both weights and underlying ImageNet data retain their upstream terms.

Expanded animal detection optionally uses official
[YOLO-World small v2 weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt)
and the OpenAI CLIP ViT-B/32 pretrained encoder through the
[Ultralytics CLIP fork](https://github.com/ultralytics/CLIP), pinned to commit
`7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40` for setup and crop inference.
YOLO-World and that fork are covered by their upstream Ultralytics licensing.
The original CLIP weights and training-data terms remain applicable. Model
weights are downloaded separately and are not newly trained on user photos.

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

The optional Animals-90 training data was created by Sourav Banerjee and is
available through the [animal-wildlife mirror](https://huggingface.co/datasets/lucabaggi/animal-wildlife)
of the [original Kaggle dataset](https://www.kaggle.com/datasets/iamsouravbanerjee/animal-image-dataset-90-different-animals).
Its original listing uses "Other (specified in description)" licensing and
describes images sourced from Google Images. Do not infer a blanket public-domain
license. This repository does not redistribute those images. Original image
rights and dataset terms still apply. The optional trained classifier is a new
linear head on the separately downloaded pretrained MobileNet features.
