# Common-object fine-tuning experiment

## Completed run

All 15 epochs completed on CPU. Checkpoints are saved at
`results/training/custom3/weights/best.pt` and `last.pt`; the training log is
`results/common-training.log`. Training preserved the original pretrained hash.

Both models were evaluated at 416 px on the same 16 test images:

| Metric | Pretrained | Fine-tuned |
|---|---:|---:|
| Precision | 0.7754 | 0.7266 |
| Recall | 0.6347 | 0.5820 |
| mAP50 | 0.7486 | 0.7279 |
| mAP50-95 | 0.5857 | 0.5736 |

The candidate failed the deployment policy (`approved: false`) and was not
deployed. The app continues to use the pretrained model. Full metrics and
confusion matrices are under
`results/evaluation/20261206T080143713628Z/`, with the comparison in
`comparison.json`. These are measurements on this small sample, not general
accuracy estimates. More representative labelled data is needed before another
improvement experiment; adding epochs alone did not improve this run.

This is a small 15-epoch experiment using the official labelled COCO128 sample
archive already downloaded for testing, not a replacement for full COCO training.
Two images without explicit annotation files (250 and 508) were excluded. No
unlabelled images or screenshots were used for training.

The remaining 126 images were sorted by filename and shuffled with seed
20261206, then split into 94 training, 16 validation and 16 test images. Original
annotations and the pretrained model's 80-class vocabulary were retained.
Exact duplicate content and invalid annotations are checked before training.
`dataset.py` permits a 0.000001 coordinate rounding tolerance at image edges.

The dataset is under `datasets/common_objects_experiment/`, configured in
`training/common_objects.yaml`. Commands from the project directory:

```bat
.venv\Scripts\python.exe train.py --data training\common_objects.yaml --epochs 15 --imgsz 416 --batch 4 --device cpu
.venv\Scripts\python.exe evaluate.py --data training\common_objects.yaml --custom results\training\custom3\weights\best.pt --imgsz 416 --batch 4 --device cpu
```

Use the actual output folder printed by training if it differs from `custom3`.
The pretrained weights are preserved. A candidate is not deployed unless it
meets the existing precision, recall and mAP50-95 evaluation policy.

These splits are held out from this fine-tuning run only. COCO128 images come
from COCO, on which the original weights were pretrained, so this comparison
cannot establish performance on unseen real-world images. Many classes have
very few examples, and some, including cow, have none in this sample. Additional
epochs alone do not fix missing training coverage or guarantee fewer mistakes.
Use independent, representative labelled photos and correctly labelled
background/negative examples for a meaningful improvement project.
