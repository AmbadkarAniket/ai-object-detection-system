"""Optional local proposal detection and animal-name checks using YOLO-World/CLIP."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIRECTORY = ROOT/'weights/expanded'
RECORD = DIRECTORY/'setup.json'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def overlap(first, second):
    intersection = max(0, min(first[2],second[2])-max(first[0],second[0])) * max(0,min(first[3],second[3])-max(first[1],second[1]))
    a = max(0,first[2]-first[0])*max(0,first[3]-first[1])
    b = max(0,second[2]-second[0])*max(0,second[3]-second[1])
    return intersection/max(a+b-intersection,1), intersection/max(min(a,b),1)


def remove_duplicates(rows):
    kept = []
    for row in sorted(rows, key=lambda row: row['confidence'], reverse=True):
        if any(row['category'] == old['category'] == 'Animal' and row['label'] == old['label']
               and (overlap(row['box'],old['box'])[0] >= .5 or overlap(row['box'],old['box'])[1] >= .85)
               for old in kept):
            continue
        kept.append(row)
    return kept


class ExpandedAnimalDetector:
    def __init__(self, enabled=True):
        self.enabled, self.model, self.error = enabled, None, None

    def available(self):
        if not self.enabled or self.error:
            return False
        try:
            record = json.loads(RECORD.read_text())
            return record.get('enabled') is True and all((DIRECTORY/name).is_file() for name in record['sha256'])
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def load(self):
        if self.model is not None:
            return
        record = json.loads(RECORD.read_text())
        for name, expected in record['sha256'].items():
            if name not in {'world.pt','ViT-B-32.pt','text_features.pt'} or sha(DIRECTORY/name) != expected:
                raise ValueError('Expanded detector weight hash mismatch.')
        import torch
        import clip
        from ultralytics import YOLOWorld
        self.encoder, self.transform = clip.load(str(DIRECTORY/'ViT-B-32.pt'), device='cpu')
        data = torch.load(DIRECTORY/'text_features.pt', map_location='cpu', weights_only=True)
        self.names, self.text_features = data['names'], data['features']
        self.animals = set(data['animals'])
        self.model = YOLOWorld(str(DIRECTORY/'world.pt'))

    def classify(self, image, rows):
        import torch
        output = []
        for start in range(0,len(rows),8):
            batch = rows[start:start+8]
            tensors = [self.transform(image.crop(tuple(row['box']))) for row in batch]
            with torch.inference_mode():
                features = self.encoder.encode_image(torch.stack(tensors)).float()
                features = features/features.norm(dim=-1,keepdim=True)
                probabilities = (100*features@self.text_features.T).softmax(1)
            for values in probabilities:
                index = int(values.argmax()); name = self.names[index]
                score = float(values[index])
                # Rat/mouse ambiguity is reported as a broader name rather
                # than claiming an exact species from an unclear crop.
                if name in {'rat','mouse'}:
                    rat, mouse = float(values[self.names.index('rat')]), float(values[self.names.index('mouse')])
                    if min(rat,mouse) >= max(rat,mouse)*.25:
                        name, score = 'rodent', rat+mouse
                output.append((name,score))
        return output

    def augment(self, image, detections):
        if not self.available():
            return detections
        try:
            self.load()
            # Low-score boxes are proposals only. They must pass a separate
            # animal-name check before being counted, and remain uncertain.
            result = self.model.predict(image, conf=.03, imgsz=640, agnostic_nms=True,
                                        max_det=64, verbose=False)[0]
            proposals = [{'label':result.names[int(box.cls.item())],
                          'confidence':float(box.conf.item()),
                          'box':[round(float(x),2) for x in box.xyxy[0].tolist()]}
                         for box in result.boxes if min(float(box.xyxy[0][2]-box.xyxy[0][0]),
                                                       float(box.xyxy[0][3]-box.xyxy[0][1])) >= 8]
            checks = self.classify(image, detections+proposals) if detections or proposals else []
            updated = []
            for row, (name, score) in zip(detections, checks):
                row = dict(row)
                # Preserve existing confirmed predictions and all people.
                if (row['label'] != 'person' and row['verification']['status'] in {'uncertain','unavailable'}
                        and name in self.animals and score >= .5):
                    row.update(label=name, category='Animal', confidence=score,
                               verification={'status':'uncertain','label':name,'classifier_label':name,
                                             'classifier_confidence':score,'source':'clip_open_vocabulary'})
                updated.append(row)
            for row, (name, score) in zip(proposals, checks[len(detections):]):
                if name not in self.animals or score < .5:
                    continue
                # Existing boxes already cover this object. Different names
                # do not cause a second count on a near-identical box.
                if any(overlap(row['box'], old['box'])[0] >= .5 for old in updated):
                    continue
                updated.append({'label':name,'category':'Animal','confidence':score,
                                'detector_label':row['label'],'detector_confidence':row['confidence'],
                                'box':row['box'],'verification':{'status':'uncertain','label':name,
                                    'classifier_label':name,'classifier_confidence':score,
                                    'source':'clip_open_vocabulary'}})
            return remove_duplicates(updated)
        except Exception:
            self.error = 'Expanded animal detection is unavailable; standard detection was used.'
            return detections
