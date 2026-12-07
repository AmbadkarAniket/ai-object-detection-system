# AI Object Detection System

## Secondary animal and object check

Run `python setup_verifier.py` once to download the official torchvision
MobileNet V3 Small ImageNet-1K classifier weights (existing PyTorch/torchvision
dependencies are used). The default PyTorch detector then checks object crops
with this second model. It can refine confident animal labels, including tiger,
which is absent from COCO's 80 detector classes. YOLO still supplies the boxes;
this does not make it a detector for every ImageNet class.

The details table shows model agreement, label updates or uncertainty. Animal
disagreements without a strong alternative retain the detector's suggestion
and are flagged uncertain. Object disagreements are flagged rather than forcibly renamed. People are not
classified by this check. Missing verifier weights leave detection available
with the check marked unavailable. The optional ONNX-only path retains its
original detector-only behavior. Classifier checks are predictions, not proof
that an object is correct; representative evaluation is still required.

An optional 90-class animal-name head can be trained on the public Animals-90
dataset, using the same frozen MobileNet backbone. The reproducible preparation,
viewpoint augmentation, held-out evaluation and activation requirements are in
[training/ANIMALS90.md](training/ANIMALS90.md). The loader accepts only an approved
checkpoint matching both weight-file hashes; missing approval keeps the original
ImageNet check available. Only confident animal crops use this head. The existing
YOLO detector still determines which animals have boxes, so this does not locate
all 90 classes or recognize every animal species. Computer `mouse` detections keep
their object category unless an animal classifier actually supplies the label.

The included approved head achieved **83.65% top-1 accuracy** on 1,046 held-out
Animals-90 images. Accepted predictions were **92.10% correct** at **84.70%
coverage;** synthetic-view accuracy was **83.56%**. These measure classification
on that dataset, not full-app detection accuracy. Install the base verifier
weights with `python setup_verifier.py`, then restart the local app to use it.

Cat/dog crops have an additional optional check using official pretrained
EfficientNet V2 Small weights, also downloaded by `setup_verifier.py` (about
83 MB). It compares a standard view with a padded view preserving the entire
animal and its aspect ratio. Consistent but weak predictions remain tentative:
boxes show `?` and object details show **Uncertain**. Counts include tentative
labels; they are not confirmed counts. Strong agreement can update a label.
Missing optional weights retain the existing crop-classification path. This
adds CPU inference time without adding a dependency or using a paid service.

## Optional expanded animal detection

The PyTorch app can also use local YOLO-World box proposals with CLIP crop
classification. Unlike the 90-class classifier alone, this can propose boxes
for additional animals. Existing confirmed labels and people are preserved.
New animal proposals must pass the crop check and remain marked `?`; scores are
uncalibrated model predictions. Rat/mouse ambiguity is labelled **rodent**.
Duplicate animal boxes are collapsed before drawing and counting.

Prepare this optional component explicitly, with the existing environment active:

```bat
python -m pip install -r requirements-open-vocabulary.txt
python setup_expanded_detector.py --activate
python app.py
```

This downloads official pretrained YOLO-World small weights and the CLIP
ViT-B/32 encoder, then saves a vocabulary of 166 names and crop-classification
features. It does not train either model. Runtime files under `weights/expanded/`
are about 380 MB; setup caches use additional space under `results/`. Large
weights and user photographs are excluded from Git. Setup records hashes and
runtime loads only local matching files. No download, tokenizer installation or
paid API call happens during website inference. Missing files keep the original
detector available; `/model-info` reports expanded-component availability/errors.
The ONNX and approved custom-detector paths keep their original behavior.

The supplied mixed-pet example returned 11 animals: four dogs, two cats, rabbit,
ferret, parrot, budgerigar and rodent. This is a regression example, not an
accuracy benchmark or a guarantee for other images. The Animals-90 accuracy
above measures only that classifier, not this combined detection pipeline.
The extra models increase CPU memory use and analysis time, especially on the
first request.

Upload a photo, detect real objects, view labelled boxes, and count people,
animals and other objects. Built with Python, Flask, YOLO11 nano and plain
HTML/CSS/JavaScript. No React, Node application or database is required.

**Everyday use:** double-click `Start Object Detector.bat`. It opens the app in
your browser. Choose a photo and click **Analyze**. The standard model and confidence threshold are applied automatically.
Detailed object names and categories are under **Show object details**.
Results appear after analysis. If the launcher starts a new instance, a small
Open/Stop window lets you close it. If the standard server is already running,
the launcher opens that instance instead. First-time setup is described below.

A Flask dashboard that runs real YOLO11 nano object detection. Upload a
JPG/PNG, compare original and annotated images, and view object names,
individual counts, and Human / Animal / Non-living / Unknown totals. No custom
dataset is needed for the pretrained model. No detection results are hardcoded.

## Windows setup (CMD)

Use **64-bit Python 3.11** from python.org. PyTorch cannot run on 32-bit Python.
The pinned dependencies target Python 3.11 on Windows x64. Internet access is
needed for dependencies and the initial model download. Subsequent pretrained
inference works offline. Run these in **Command Prompt**, not Python's `>>>` shell:

```bat
cd /d D:\task\object_detection
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python setup_model.py
python app.py
```

Open http://127.0.0.1:5000 in your browser. Keep the CMD window open; stop with
Ctrl+C. The Flask development server binds to localhost and runs without debug.
For another project location, change the first command. If this workspace's
prepared `.venv` already exists, just activate it and run `python app.py`.

Choose an image and click **Analyze**.
The initial request may take longer while YOLO initializes. CPU inference is
supported; train.py and evaluate.py select CUDA when PyTorch reports it available,
otherwise CPU. If using NVIDIA GPU training, install the matching torch/torchvision
build from the official PyTorch selector in the same environment before training.
CPU is the simplest starting point; reduce batch size if memory is limited.

The setup command downloads official `yolo11n.pt` into `weights/pretrained/`.
Existing weights are preserved. Missing/corrupt weights produce clear errors;
web startup does not download or train anything. To restore a corrupt download,
stop the server, remove only the corrupt model file, then rerun setup. Only load
trusted `.pt` files: PyTorch checkpoints are executable model artifacts.

## What the AI does

**Object detection** finds individual objects and draws a bounding box around
each. **Image classification** assigns one or more labels to the whole image.
This application performs detection, then categorizes each detected class using
a separate mapping. It does not identify a person's personal identity.

**YOLO** means “You Only Look Once”, a family of neural networks that predicts
object locations and classes in one forward pass. YOLO11 nano is a compact
model, pretrained on COCO's 80 detection classes. It can detect classes including
person, cow, cat, dog, horse, bird, vehicles, chair, laptop, cell phone, dining
table and TV. It cannot recognize every possible object. Names match the model:
for example `cell phone`, `dining table`, and `tv`. See `/model-info` for model
availability; the model's actual names drive every returned detection.

Confidence is a model prediction score, **not measured accuracy**. Results depend
on lighting, image size, occlusion and similarity to training data. Raising the
threshold hides less confident predictions. No-object output means no detections
passed the threshold; it does not prove the image contains no objects.

Ties use a stricter minimum prediction score of 0.75 to reduce confusion with
shirt openings and folds. This class-specific filter is configured in
`detection.py`; it applies to boxes and counts together. It can miss real ties
and does not guarantee correct detections. Other classes keep the normal
threshold. The simple UI does not display confidence controls.

Pretrained weights contain learned features from labelled images. **Transfer
learning** starts with those features and fine-tunes them on your own labelled
data rather than training a network from scratch. This is optional and is always
run separately from the web app.

## Prepare and train your custom dataset

Read [training/README.md](training/README.md) for annotation format and split rules.
Create this layout, then edit `training/data.yaml` to match the real class names:

```text
datasets/my_dataset/
  train/images/     train/labels/
  val/images/       val/labels/
  test/images/      test/labels/
```

Every image needs a matching `.txt` annotation. Each object is
`class_id x_center y_center width height` with normalized coordinates.
An empty file is allowed only for a verified background image. Label with a tool
such as CVAT or Label Studio and export YOLO detection format. Keep independent
training, validation and test scenes. Exact duplicate images are rejected.
The sample YAML supplies no dataset and no training results.

```bat
cd /d D:\task\object_detection
.venv\Scripts\activate.bat
python train.py --data training\data.yaml --epochs 50 --imgsz 640 --batch 8
```

For a low-memory CPU machine:

```bat
python train.py --data training\data.yaml --epochs 20 --imgsz 416 --batch 2 --device cpu
```

The validator checks real images and bounding-box annotations first. Training
uses augmentation and saves `best.pt`, `last.pt`, metrics and plots to a new
`results/training/custom*/` folder. The console prints its exact location.
It never overwrites the pretrained model or automatically deploys a checkpoint.
Training can be slow on CPU; a short run verifies execution but does not establish
model quality. Windows multiprocessing is guarded by `if __name__ == '__main__'`
and workers are set to zero for a simpler Windows setup.

## Evaluate and enable custom weights

Run both models on the **same held-out test set**, using identical image size
and settings. Adjust the checkpoint path to the folder printed by training:

```bat
python evaluate.py --data training\data.yaml --custom results\training\custom\weights\best.pt --imgsz 640 --batch 2
```

The output includes precision, recall, mAP50 and mAP50-95. Precision describes
how many predictions are correct; recall describes how many labelled objects
are found. mAP summarizes detection precision/recall across classes: mAP50 uses
IoU 0.50, while mAP50-95 averages IoU thresholds from 0.50 through 0.95.
IoU measures box overlap. Confusion matrices show class mix-ups and background
errors. JSON, plots, confusion matrices and per-model validation outputs are
written under `results/evaluation/<timestamp>/`. Inspect these, particularly
per-class results and missed objects. No accuracy numbers are supplied in advance.

Class names must match exactly, and every test class must be supported by both
models. Evaluation remaps class IDs so a custom COCO subset/order is supported.
A brand-new class unsupported by pretrained YOLO requires a separately designed
baseline and deployment policy; this comparison rejects it instead of inventing
a baseline result. Add new categories in `categorization.py` when appropriate.

To evaluate and deploy only if the policy passes:

```bat
python evaluate.py --data training\data.yaml --custom results\training\custom\weights\best.pt --batch 2 --deploy
```

By default, candidate mAP50-95 must be at least 0.40, precision at least 0.50,
recall at least 0.50, and all three must meet or exceed their pretrained baseline.
Thresholds can be configured via `--min-map`, `--min-precision`, `--min-recall`.
Choose requirements before evaluation; repeated test-set tuning biases results.
This simple aggregate gate cannot replace representative per-class review.

On success, the command copies to `weights/custom/best.pt` and writes an approval
record containing model and dataset hashes. Restart/refresh the dashboard, then
use `model=custom` with the detection API. The simple dashboard uses pretrained weights. Pretrained remains the default and can
always be selected. Changing either approved weight file invalidates approval.
Changing the dataset requires reevaluation. Run evaluation again after retraining.
Keep approval records and model directories under the control of the local operator.

## API

| Route | Behavior |
|---|---|
| `GET /` | Dashboard |
| `POST /detect` | Multipart `image`, optional `model=pretrained/custom`, `confidence=0.05..0.95` |
| `GET /health` | Loads/checks pretrained model; 200 ready or 503 degraded |
| `GET /model-info` | Default and available/loaded model statuses |

`/detect` returns JSON with `model`, `detections` (label, confidence 0–1,
category, xyxy box), `total`, `object_counts`, `category_counts`, `message`, and
`processed_image` as a JPEG data URL. Box coordinates refer to the processed
image, resized to fit within 2560 × 2560 while preserving aspect ratio. The
browser preserves the original preview. Failures return an `error` string;
invalid input is 400, oversized requests 413, unexpected inference failure 503.

CMD health and upload examples, while the server is running:

```bat
curl http://127.0.0.1:5000/health
curl http://127.0.0.1:5000/model-info
curl -X POST -F "image=@C:\Pictures\cow.jpg" -F "model=pretrained" -F "confidence=0.25" http://127.0.0.1:5000/detect
```

Image files can be up to 30 MB (30 × 1024 × 1024 bytes) and 100 megapixels.
Large photos are resized to fit within 2560 × 2560 before inference; JPEG draft
decoding reduces memory use before the resized image is converted to RGB.
The HTTP request limit includes an extra 1 MB for multipart form overhead. Extensions
and decoded formats are checked. Camera JPG files containing JPEG-compatible MPO
data are supported by analyzing only their primary picture. Extra/depth pictures
in an MPO are not analyzed. EXIF orientation is applied. Images stay
in memory and are discarded after the request; no user-controlled filesystem
paths are used. The `uploads/` folder is reserved and unused. Inference results
are sent directly to the browser rather than written to disk. Server errors are
logged locally, with a generic message returned to the client. Keep this local
development app on localhost; it is not a multi-user production deployment.

## Modules

| File/folder | Purpose |
|---|---|
| `app.py` | Flask routes, upload validation, safe errors |
| `detection.py` | Model caching, inference lock, approval checks, boxes and JSON |
| `categorization.py` | Independent class-to-category mapping |
| `verification.py`, `animal_classifier.py` | Crop classification and approved animal-name head |
| `prepare_animals90.py`, `train_animals.py` | Public animal dataset preparation and classifier training |
| `setup_model.py` | Explicit one-time pretrained download |
| `onnx_backend.py` | Optional CPU-only ONNX inference |
| `export_onnx.py` | Export pretrained weights for the optional ONNX runtime |
| `dataset.py` | Strict dataset validation and normalized YAML creation |
| `train.py` | Transfer learning, CPU/GPU selection and checkpoints |
| `evaluate.py` | Same-test-set comparison, metrics, plots and optional approval |
| `templates/`, `static/` | HTML, CSS and vanilla JavaScript dashboard |
| `training/` | Dataset configuration template and labelling guide |
| `weights/pretrained/`, `weights/custom/` | Separate model files |
| `datasets/` | Your labelled data; not bundled |
| `uploads/` | Reserved; uploads are processed in memory |
| `results/` | Training/evaluation outputs and test reports |
| `tests/` | API validation tests and actual-inference smoke runner |

Models are loaded once per selection and reused. An inference lock serializes
access to YOLO's mutable predictor. Selecting an unapproved custom model returns
an error and leaves pretrained available. There is no silent model substitution.

## Verification

```bat
python -m unittest discover -s tests -p "test_*.py" -v
```

Validation tests use a detector double only to assert invalid input never reaches
inference. The following runner uses **real YOLO weights**, not a detector double.
Download the official COCO128 sample archive (for smoke testing only):

```bat
mkdir tests\assets
curl -L https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip -o tests\assets\coco128.zip
powershell -NoProfile -Command "Expand-Archive -LiteralPath tests\assets\coco128.zip -DestinationPath tests\assets -Force"
curl -L http://images.cocodataset.org/val2017/000000412887.jpg -o tests\assets\cow-field.jpg
curl -L http://images.cocodataset.org/val2017/000000219578.jpg -o tests\assets\catdog.jpg
python tests\real_inference.py
python tests\live_http.py
```

The runner selects fixtures
from their annotations for cow, cats/dogs, human, vehicle, furniture/electronics,
and mixed scenes, and checks a generated blank image. A missing fixture is
reported as not tested. Results are written to `results/real_inference.json`;
API consistency assertions do not claim every ground-truth object was detected.
These are smoke tests, not a model accuracy evaluation. Supply your own labelled
held-out dataset for reliable evaluation and custom training.

The completed local verification is recorded in [VERIFICATION.md](VERIFICATION.md).
To reproduce the tiny pipeline execution check (not a quality experiment):

```bat
python tests\prepare_training_smoke.py
python train.py --data tests\assets\training_smoke\data.yaml --epochs 1 --imgsz 128 --batch 2 --device cpu
python evaluate.py --data tests\assets\training_smoke\data.yaml --custom results\training\custom\weights\best.pt --imgsz 128 --batch 2 --device cpu
```

Use the actual training output folder (`custom`, `custom2`, etc.) in the last
command. The sample smoke checkpoint is deliberately not deployed.

Ultralytics is distributed under AGPL-3.0 with commercial licensing options;
review its terms for your intended distribution. Sample image rights remain
with their original owners.

## References

- [Official YOLO11 model documentation](https://docs.ultralytics.com/models/yolo11/)
- [Ultralytics training](https://docs.ultralytics.com/modes/train/)
- [Ultralytics validation metrics](https://docs.ultralytics.com/modes/val/)
- [PyTorch installation selector](https://pytorch.org/get-started/locally/)

## Third-party notices

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the pretrained model
source, upstream license, and dependency notices.
