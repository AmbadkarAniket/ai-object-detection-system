# Animal-name transfer learning with viewpoint augmentation

This experiment uses the public Animals-90 classification dataset by Sourav
Banerjee, mirrored at https://huggingface.co/datasets/lucabaggi/animal-wildlife.
The upstream card describes 5,400 labelled images and 90 animal-name classes.
Some names are broad groups rather than exact biological species. This does
not cover every animal, and not every existing COCO animal is included.

The mirror's train and test partitions are preserved. Exact decoded duplicates
are removed during preparation, giving test images priority. Before training,
64-bit difference hashes with a Hamming distance of at most 2 exclude likely
near duplicates across the retained images. A stratified 20% of the remaining
training partition becomes validation data. The split manifest records every
retained path and excluded near duplicate. Subject identities and real camera
angles are not supplied, so this cannot guarantee identity-disjoint splits or
measure real front/side/rear performance separately.

This is a classification dataset, not a bounding-box dataset. Training adds an
animal-name classifier; it does not train YOLO to locate all 90 classes.
YOLO still supplies candidate boxes, so animals it misses remain undetected.
All data stays local under the ignored `datasets/` directory. Dataset cards and
original image rights still apply; images are not redistributed in GitHub.

## Training method

The existing pretrained MobileNet V3 Small backbone and its pretrained feature
projection are frozen. A new 90-class linear head learns animal names using
cached features from two randomly augmented views of each training image.
Augmentation includes random crop/scale, horizontal flip, rotation up to 15
degrees, perspective distortion of 0.15, and mild color jitter. Image transforms
cannot invent a true rear/side view from a single photograph; genuine viewpoint
diversity remains necessary.

The head uses AdamW, label-smoothed cross-entropy, and early stopping based on
validation accuracy. Feature normalization, temperature calibration and the
acceptance threshold are fitted only from training/validation data. Test data
is evaluated after checkpoint selection. A fixed-seed, transformed copy of test
images provides an additional synthetic-view robustness check, not a real-angle
benchmark. Training weights and predictions are never fabricated.

## Predeclared acceptance policy

Validation must identify a confidence threshold reaching 90% accepted-label
precision with at least 20% coverage. On held-out test data, the candidate must
reach all of: 65% top-1 accuracy, 60% macro F1, 85% precision for accepted labels,
15% acceptance coverage, and 50% synthetic-view accuracy. Otherwise it remains
an experiment and the current classifier stays active. These project thresholds
are not universal accuracy guarantees.

```bat
.venv\Scripts\python.exe prepare_animals90.py
.venv\Scripts\python.exe train_animals.py --epochs 100 --views 2 --batch 32
```

Results are written to `results/animals90/`: split manifest, training history,
metrics, confusion matrix CSV, cached features and the selected `best.pt`.
No paid computation or cloud training is used.

## Completed local run

The retained split contained 2,807 training, 703 validation and 1,046 test
images. Preparation excluded one exact duplicate; the additional difference-hash
filter excluded 843 likely near duplicates. Early stopping finished after 17
epochs; the selected checkpoint reached 84.35% validation accuracy.

| Held-out classification measure | Result |
|---|---|
| Top-1 accuracy, all 90 classes | 83.65% |
| Macro F1 | 83.75% |
| Synthetic-view top-1 accuracy | 83.56% |
| Precision among accepted labels | 92.10% |
| Fraction of test images accepted | 84.70% |

Validation selected a 0.60 acceptance threshold. All predeclared checks passed.
The selected linear head and evaluation record are installed under
`weights/animals90/`. They require the matching base weights downloaded by
`python setup_verifier.py`. Hashes in `approval.json` bind the evaluation to both
files. The record includes the 90 supported names and training history.

These are dataset classification results, not end-to-end detection accuracy or
a guarantee for unseen photographs. Low-confidence labels fall back to the
existing ImageNet check. Strong disagreement between classifiers is shown as
uncertain. The optional ONNX inference path continues using its detector alone.
