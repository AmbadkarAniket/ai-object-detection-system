# Verification record

## Expanded mixed-animal regression

The optional YOLO-World/CLIP component was checked on the locally supplied
mixed-pet photograph through the real Flask API. It returned 11 animals:
`dog: 4`, `cat: 2`, `rabbit: 1`, `ferret: 1`, `parrot: 1`, `budgerigar: 1`,
`rodent: 1`. Rat/mouse ambiguity remains a broad rodent label. New labels stay
uncertain. No expected counts or image coordinates are used by application
inference; expectations belong only to the regression runner:

```bat
python tests/animal_regression.py --image path/to/photo.jpg --expect dog=4 cat=2 rabbit=1 ferret=1 parrot=1 budgerigar=1 rodent=1
```

The runner writes a JSON report and annotated preview under ignored `results/`.
No uploaded photograph is bundled or used to train a model. This verifies one
example, not general accuracy of the new combination. Default thresholds are
inference heuristics, not a calibrated species-recognition guarantee.

All 42 validation tests passed. Real API smoke cases, the earlier two-dog/two-cat
image, tiger correction, held-out zebra and the ONNX path also passed. The running
localhost server returned HTTP 200 with the same 11-animal counts and reported
the expanded component available.


## Four-pet regression

The supplied screenshot contains two dogs and two cats. Previously YOLO labelled
all four as dogs and the MobileNet head falsely marked one cat as matched.
An optional official EfficientNet V2 Small checker now compares standard and
aspect-preserving padded crops for cat/dog detections. Tentative changes stay
`uncertain`; annotation boxes include `?`, and counts include tentative labels.
The 90-class head no longer confirms an ambiguous pet label by itself.

Both the lossless screenshot crop and a JPEG copy returned two dogs and two
tentative cats. JPEG compression exposed overlapping detector cat/dog boxes on
the same cat. After classification, animal boxes with the same final name and
at least 0.8 IoU are collapsed before annotation and counting.

The real regression runner can check a locally supplied photograph:

```bat
python tests/pet_regression.py --image path/to/photo.jpg --cats 2 --dogs 2
```

The screenshot and extracted crops are kept outside version control. This is a
regression check, not a held-out accuracy benchmark for the new pet inference
policy. The previous Animals-90 metrics still describe its classifier alone.


## Analyze button fix

A later live browser check reproduced an old cached HTML page being served with
the updated JavaScript. The old HTML lacked the new results container, which
broke image selection before analysis. Template auto-reloading and versioned
static asset URLs now keep local updates in sync. The stale server was restarted.
Browser verification then successfully selected `catdog.jpg`, clicked Analyze,
and displayed the processed image with cat, dog, couch and remote detections.
No browser console errors were recorded. A regression test checks that a running
application reloads changed templates.

Verified on Windows x64 with official Python 3.11.9, PyTorch 2.6.0 CPU,
Ultralytics 8.3.235, and the pinned requirements. A local 64-bit environment and
official YOLO11 nano weights are present. The initially available 32-bit Python
was unsuitable for PyTorch; the official x64 runtime is at
`D:\task\.python-official\python.exe`. The project's `.venv` uses it.

## API and real detections

`tests/real_inference.py` ran actual pretrained YOLO inference through Flask's
test client on all seven requested scene types. Raw boxes and confidence scores
are in `results/real_inference.json`. Every request returned 200 and count/score
consistency checks passed. The following are predictions, not ground truth:

| Scene | Returned predictions |
|---|---|
| One visible cow (COCO val 412887) | 4 cow boxes — overlapping false positives on a close-up |
| Cat and dog (COCO val 219578) | cat 1, dog 1, couch 1, remote 1 |
| Human (COCO128 36) | person 1, umbrella 1 |
| Vehicles (COCO128 64) | car 1, truck 1, clock 1, stop sign 1 |
| Furniture and electronics (COCO128 241) | couch 2, remote 1, person 6, cup 2, bottle 1, potted plant 1 |
| Mixed scene (COCO128 49) | person 7, horse 2, potted plant 1 |
| Blank white image | 0 objects; no-object message |

The single-cow image exposes a real limitation: the model can produce duplicate
or incorrect detections. Counts reflect predictions rather than guaranteed
physical object counts. The original candidate fixture (COCO val 289393)
contained toy animals and was unsuitable as the primary real-cow example.
No predictions were fabricated to make these checks appear accurate.

`tests/live_http.py` started an actual Werkzeug HTTP server, fetched `/`, both
static assets, `/health`, `/model-info`, and posted a real image to `/detect`.
All returned 200; upload detected cat/dog/couch/remote. See `results/live_http.json`.
Standalone server startup also succeeded. Initial browser access was unavailable;
the later live browser upload check described above succeeded. Responsive
rendering across device sizes remains unverified. JavaScript syntax was checked with
`node --check static/script.js`; Node is not an application dependency.

## Training and evaluation

The smoke dataset uses six distinct, actually labelled COCO128 person images,
split two each into train/val/test. Training completed one CPU epoch at 128 px,
batch 2, and saved `best.pt` and `last.pt` in `results/training/custom2/weights/`.
Plots, confusion matrices and CSV were generated. See `results/training-smoke.log`.
An older interrupted attempt is under `results/training/custom/`.

Both models were then evaluated on the same two held-out smoke-test images.
Evaluation produced precision, recall, mAP50, mAP50-95 and confusion matrices
under `results/evaluation/20261205T221311187589Z/` (UTC directory timestamp).
The comparison recorded `approved: false`; the tiny checkpoint was not deployed.
This demonstrates execution of training and evaluation only. Six sample images,
one epoch, and COCO samples potentially seen by the pretrained model do not
establish accuracy or generalization. Use your own independent dataset.

## Validation checks

`python -m unittest discover -s tests -p "test_*.py" -v` covers dashboard routing,
missing/corrupt/disallowed/oversized uploads, incorrect actual image formats,
invalid confidence values, categories, dataset annotation bounds, missing labels,
duplicate content, valid dataset parsing, unknown model selection, missing model
files, custom approval requirements, and approval invalidation after weights change.
`python -m pip check` reports no broken requirements.

During testing, the unpinned Polars 2.2 native runtime stalled under this machine's
application-control environment. Pinning Polars 1.31.0 resolved training and plot
generation. The final requirements include that pin. Application code was not
modified to invent or bypass training results.

## Fixture sources

- Official COCO128 archive: https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip
- Cow: http://images.cocodataset.org/val2017/000000412887.jpg
- Cat and dog: http://images.cocodataset.org/val2017/000000219578.jpg
- COCO annotation mirror used to locate fixtures: https://github.com/eembc/mlmark/blob/main/datasets/COCO2017/annotations/instances_val2017.json

Image license metadata is retained in `tests/assets/instances_val2017.json`.
Downloaded test assets and generated results are excluded by `.gitignore`.
