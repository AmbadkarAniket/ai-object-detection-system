# Preparing a dataset

Create `datasets/my_dataset/` with `train/images`, `train/labels`, `val/images`,
`val/labels`, `test/images`, and `test/labels`. The sample `data.yaml` is a
template, not a supplied training dataset. Edit its class list to match yours.

For `train/images/cow01.jpg`, supply `train/labels/cow01.txt`. Each object is one
line: `class_id x_center y_center width height`. Coordinates are normalized to
0–1 using image width and height. Class IDs start at zero. A box centered at
the image center with half its width and height is `0 0.5 0.5 0.5 0.5`.
Use a labelling tool such as CVAT or Label Studio and export YOLO detection format.
Inspect every annotation. Do not train on arbitrary unlabelled images. A verified
background image has an explicitly empty `.txt` file.

Split independent scenes approximately 70%/20%/10%. Keep adjacent video frames,
near duplicates, and the same subjects/scenes in one split to avoid leakage.
Never train on or tune thresholds against the held-out test set. The validator
checks missing files, image decoding, duplicate content, class IDs, finite
coordinates, and box bounds across all three splits. It requires at least one
annotated object in each split. This simple project supports directory splits,
JPG/PNG files, and bounding-box annotations (not segmentation polygons).

Training starts from a fresh pretrained model every run. Augmentation includes
horizontal flips, HSV changes, and mosaic (disabled for the final ten epochs).
Consider whether flips/colors make sense for your classes. `best.pt` is selected
using validation data; `last.pt` is the latest epoch. Both are saved under the
printed `results/training/.../weights/` directory. Original weights stay intact.

Evaluation requires each test class to be supported by both models. A custom
subset/order of COCO names is supported by remapping label IDs per model. New
classes such as `tractor` cannot be fairly compared with COCO's pretrained model;
evaluation rejects that comparison and does not approve deployment. To support
new classes, design a separate baseline and evaluation policy before changing
this gate. Extend `categorization.py` for new category mappings.

Approval requires custom mAP50-95 >= max(0.40, baseline mAP50-95), precision >=
max(0.50, baseline precision), and recall >= max(0.50, baseline recall), by default.
These are configurable project thresholds, not a guarantee of quality. Metrics
are aggregate over labelled classes, so inspect per-class metrics, confusion
matrices, failures, and representative deployment images too. A small test set
cannot establish reliable generalization. Do not repeatedly tune against it.
