"""Reusable YOLO models. No download or training happens during web startup."""
import base64
import hashlib
import io
import json
import os
import threading
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw
from categorization import categorize
from verification import CropVerifier
from expanded_detection import ExpandedAnimalDetector

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'results/.ultralytics'))
Path(os.environ['YOLO_CONFIG_DIR']).mkdir(parents=True, exist_ok=True)
PRETRAINED = ROOT / 'weights/pretrained/yolo11n.pt'
PRETRAINED_ONNX = ROOT / 'weights/pretrained/yolo11n.onnx'
CUSTOM = ROOT / 'weights/custom/best.pt'
APPROVAL = ROOT / 'weights/custom/approval.json'
# Small clothing details can be confused with shirt folds. Prefer fewer false
# tie detections; this heuristic may also omit less certain genuine ties.
CLASS_CONFIDENCE_FLOORS = {'tie': 0.75}


def intersection_over_union(first, second):
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, right-left) * max(0, bottom-top)
    area = ((first[2]-first[0]) * (first[3]-first[1])
            + (second[2]-second[0]) * (second[3]-second[1]) - intersection)
    return intersection / area if area > 0 else 0.


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def custom_approved():
    try:
        report = json.loads(APPROVAL.read_text())
        return (report['approved'] is True and CUSTOM.is_file()
                and report['custom_sha256'] == fingerprint(CUSTOM)
                and report['pretrained_sha256'] == fingerprint(PRETRAINED))
    except (OSError, ValueError, KeyError):
        return False


class ModelManager:
    def __init__(self):
        self.models = {}
        self.lock = threading.RLock()
        self.errors = {}
        self.active = 'pretrained'
        self.runtime = os.getenv('INFERENCE_RUNTIME', 'pytorch')
        self.verifier = CropVerifier(enabled=self.runtime == 'pytorch')
        self.expanded = ExpandedAnimalDetector(enabled=self.runtime == 'pytorch')

    def model_path(self, selection):
        if selection == 'pretrained':
            return PRETRAINED_ONNX if self.runtime == 'onnx' else PRETRAINED
        return CUSTOM

    def load(self, selection):
        if selection not in ('pretrained', 'custom'):
            raise ValueError('Choose pretrained or custom.')
        if selection == 'custom' and not custom_approved():
            raise ValueError('Custom weights need a passing evaluation. Run evaluate.py first.')
        if self.runtime == 'onnx' and selection == 'custom':
            raise ValueError('Custom weights are unavailable on this server.')
        path = self.model_path(selection)
        if not path.is_file():
            raise ValueError('Model weights are missing. Run python setup_model.py.')
        signature = (path.stat().st_mtime_ns, path.stat().st_size)
        with self.lock:
            if selection not in self.models or self.models[selection][0] != signature:
                try:
                    if self.runtime == 'onnx':
                        from onnx_backend import OnnxDetector
                        model = OnnxDetector(path)
                    else:
                        from ultralytics import YOLO
                        model = YOLO(str(path), task='detect')
                    if model.task != 'detect':
                        raise ValueError('Expected detection weights.')
                    self.models[selection] = (signature, model)
                    self.errors.pop(selection, None)
                except Exception as exc:
                    self.models.pop(selection, None)
                    self.errors[selection] = 'Model could not be loaded. Restore trusted detection weights.'
                    raise ValueError(self.errors[selection]) from exc
            return self.models[selection][1]

    def info(self):
        return {'default': 'pretrained', 'active': self.active, 'runtime': self.runtime,
                'verification_available': self.verifier.available(),
                'expanded_animals_available': self.expanded.available(),
                'expanded_animals_error': self.expanded.error, 'models': {
            key: {'file': path.name, 'exists': path.is_file(), 'loaded': key in self.models,
                  'available': path.is_file() and (key == 'pretrained' or (self.runtime != 'onnx' and custom_approved())),
                  'error': self.errors.get(key)}
            for key, path in [('pretrained', self.model_path('pretrained')), ('custom', CUSTOM)]}}

    def detect(self, image, selection='pretrained', confidence=0.25):
        # Ultralytics predictors have mutable state, so serialize inference.
        with self.lock:
            model = self.load(selection)
            result = model.predict(image, conf=confidence, imgsz=640, verbose=False)[0]
            self.active = selection
            detections = []
            annotated = image.copy()
            draw = ImageDraw.Draw(annotated)
            colors = {'Human': '#36cfc9', 'Animal': '#ffbe55', 'Non-living': '#91a7ff', 'Unknown': '#f680ab'}
            for box in result.boxes:
                name = result.names[int(box.cls.item())]
                score = float(box.conf.item())
                if score < CLASS_CONFIDENCE_FLOORS.get(name.lower(), 0.0):
                    continue
                coords = [round(float(v), 2) for v in box.xyxy[0].tolist()]
                category = categorize(name)
                verification = self.verifier.verify(image, coords, name, animal=category == 'Animal')
                original_name = name
                name = verification['label']
                category = categorize(name, animal_names=self.verifier.animal_names
                                      if verification.get('source') == 'animals90' else ())
                # Class-aware detector NMS can leave both a cat and a dog box
                # on the same animal. Refinement may give them the same name.
                # Collapse only near-identical animal boxes after refinement.
                if category == 'Animal' and any(
                        previous['category'] == 'Animal' and previous['label'] == name
                        and intersection_over_union(coords, previous['box']) >= .8
                        for previous in detections):
                    continue
                label_score = verification.get('classifier_confidence', score) if name != original_name else score
                detections.append({'label': name, 'detector_label': original_name, 'confidence': label_score,
                                   'detector_confidence': score,
                                   'category': category, 'box': coords, 'verification': verification})
            if selection == 'pretrained':
                detections = self.expanded.augment(image, detections)
            for detection in detections:
                coords, category, name = detection['box'], detection['category'], detection['label']
                verification = detection['verification']
                draw.rectangle(coords, outline=colors[category], width=3)
            for detection in detections:
                coords, category, name = detection['box'], detection['category'], detection['label']
                verification = detection['verification']
                x, y = coords[:2]
                text = name + (' ?' if verification['status'] in {'uncertain', 'unavailable'} else '')
                width = draw.textbbox((0, 0), text)[2]
                x = min(x, max(0, image.width-width-2))
                area = draw.textbbox((x, max(0, y - 16)), text)
                draw.rectangle(area, fill=colors[category])
                draw.text((x, max(0, y - 16)), text, fill='black')
            output = io.BytesIO()
            annotated.save(output, format='JPEG', quality=90)
            return {'model': selection, 'detections': detections, 'total': len(detections),
                    'object_counts': dict(Counter(d['label'] for d in detections)),
                    'category_counts': {c: sum(d['category'] == c for d in detections)
                                        for c in colors},
                    'processed_image': 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode(),
                    'message': ('Analysis complete. Some labels could not be independently confirmed.'
                                if any(d['verification']['status'] in {'uncertain', 'unavailable'} for d in detections)
                                else 'Analysis complete.') if detections else 'No recognizable objects detected.'}
