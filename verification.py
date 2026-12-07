"""Independent ImageNet crop classification; disagreement is not hidden."""
from pathlib import Path

WEIGHTS = Path(__file__).resolve().parent / 'weights/verification/mobilenet_v3_small.pth'

ALIASES = {
    'tiger': 'tiger', 'lion': 'lion', 'leopard': 'leopard', 'snow leopard': 'snow leopard',
    'jaguar': 'jaguar', 'cheetah': 'cheetah', 'cougar': 'cougar', 'lynx': 'lynx',
    'zebra': 'zebra', 'African elephant': 'elephant', 'Indian elephant': 'elephant',
    'tusker': 'elephant', 'brown bear': 'bear', 'American black bear': 'bear',
    'ice bear': 'bear', 'sloth bear': 'bear', 'ox': 'cow', 'water buffalo': 'buffalo',
    'ram': 'sheep', 'sorrel': 'horse', 'Arabian camel': 'camel',
    'laptop': 'laptop', 'notebook': 'laptop', 'computer keyboard': 'keyboard',
    'mouse': 'mouse', 'remote control': 'remote', 'television': 'tv',
    'cellular telephone': 'cell phone', 'desktop computer': 'computer',
    'mountain bike': 'bicycle', 'bicycle-built-for-two': 'bicycle',
    'motor scooter': 'motorcycle', 'moped': 'motorcycle',
    'sports car': 'car', 'racer': 'car', 'limousine': 'car', 'convertible': 'car',
    'minivan': 'car', 'cab': 'car', 'school bus': 'bus', 'minibus': 'bus',
    'trolleybus': 'bus', 'pickup': 'truck', 'tow truck': 'truck',
    'garbage truck': 'truck', 'trailer truck': 'truck',
    'airliner': 'airplane', 'warplane': 'airplane',
    'wine bottle': 'bottle', 'beer bottle': 'bottle', 'water bottle': 'bottle',
    'pop bottle': 'bottle', 'dining table': 'dining table', 'folding chair': 'chair',
    'rocking chair': 'chair', 'barber chair': 'chair', 'studio couch': 'couch',
    'microwave': 'microwave', 'refrigerator': 'refrigerator', 'toaster': 'toaster',
    'toilet seat': 'toilet', 'washbasin': 'sink', 'vase': 'vase', 'umbrella': 'umbrella',
    'backpack': 'backpack', 'neck brace': None, 'Windsor tie': 'tie',
    'banana': 'banana', 'orange': 'orange', 'broccoli': 'broccoli', 'pizza': 'pizza',
    'Granny Smith': 'apple', 'teddy': 'teddy bear', 'scissors': 'scissors',
}
ANIMALS = {'tiger', 'lion', 'leopard', 'snow leopard', 'jaguar', 'cheetah', 'cougar',
           'lynx', 'zebra', 'elephant', 'bear', 'cow', 'buffalo', 'sheep', 'horse',
           'camel', 'cat', 'dog', 'bird'}


class CropVerifier:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.model = None
        self.error = None
        self.animal_head = None
        self.animal_names = []
        from pet_verification import PetVerifier
        self.pet_verifier = PetVerifier()

    def available(self):
        return self.enabled and WEIGHTS.is_file() and not self.error

    def load(self):
        if self.model is not None:
            return
        import torch
        from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
        weights = MobileNet_V3_Small_Weights.DEFAULT
        self.names = weights.meta['categories']
        self.transform = weights.transforms()
        self.model = mobilenet_v3_small(weights=None)
        self.model.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True))
        self.model.eval()
        self.aliases = dict(ALIASES)
        # Fixed ImageNet-1K vocabulary used by these exact pretrained weights.
        assert self.names[151] == 'Chihuahua' and self.names[268] == 'Mexican hairless'
        self.aliases.update({name: 'dog' for name in self.names[151:269]})
        self.aliases.update({name: 'cat' for name in ['tabby', 'tiger cat', 'Persian cat', 'Siamese cat', 'Egyptian cat']})
        self.aliases.update({name: 'bird' for name in self.names[7:25] + self.names[80:101]})
        from animal_classifier import load_approved
        self.animal_head = load_approved(WEIGHTS)
        if self.animal_head:
            self.animal_names = self.animal_head['names']

    def verify(self, image, coordinates, label, animal=False):
        result = {'status': 'not_applicable', 'label': label, 'classifier_label': None}
        if label == 'person':
            return result  # ImageNet is not a person identity/face verifier.
        result['status'] = 'unavailable'
        if not self.available():
            return result
        try:
            self.load()
            import torch
            x1, y1, x2, y2 = coordinates
            w, h = x2-x1, y2-y1
            if min(w, h) < 8:
                result['status'] = 'uncertain'
                return result
            crop = image.crop((max(0, int(x1-w*.05)), max(0, int(y1-h*.05)),
                               min(image.width, int(x2+w*.05)), min(image.height, int(y2+h*.05))))
            if animal and label in {'cat', 'dog'}:
                pet_result = self.pet_verifier.verify(crop, label)
                if pet_result is not None:
                    return pet_result
            with torch.inference_mode():
                tensor = self.transform(crop).unsqueeze(0)
                features = self.model.avgpool(self.model.features(tensor)).flatten(1)
                projected = self.model.classifier[:2](features)
                probabilities = self.model.classifier[3](projected).softmax(1)[0]
            index = int(probabilities.argmax())
            score = float(probabilities[index])
            raw = self.names[index]
            # Sum breed probabilities into their shared class, so uncertainty
            # between dog breeds does not falsely imply uncertainty about dog.
            groups = {}
            for i, value in enumerate(probabilities):
                mapped = self.aliases.get(self.names[i])
                if mapped:
                    groups[mapped] = groups.get(mapped, 0.0) + float(value)
            proposed = max(groups, key=groups.get) if groups else None
            score = groups.get(proposed, 0.0)
            result.update(status='uncertain', classifier_label=proposed or raw,
                          classifier_raw_label=raw, classifier_confidence=score,
                          classifier_raw_confidence=float(probabilities[index]), source='imagenet')
            if animal and self.animal_head and (label in self.animal_names or label == 'bird'):
                head = self.animal_head
                with torch.inference_mode():
                    values = head['model']((projected - head['mean']) / head['std'])
                    values = (values / head['temperature']).softmax(1)[0]
                best = int(values.argmax()); animal_score = float(values[best])
                animal_name = head['names'][best]
                if animal_score >= head['threshold']:
                    # Keep strong classifier disagreement visible instead of
                    # silently overwriting an existing confident species.
                    if score >= .85 and proposed in self.animal_names and proposed != animal_name:
                        return result
                    if animal_name in {'cat', 'dog'} and (proposed != animal_name or score < .5):
                        # A head sharing this backbone is not independent
                        # confirmation of an ambiguous cat/dog prediction.
                        return result
                    result.update(status='matched' if animal_name == label else 'reclassified',
                                  label=animal_name, classifier_label=animal_name,
                                  classifier_confidence=animal_score, source='animals90')
                    return result
            if proposed == label and score >= .5:
                result['status'] = 'matched'
            elif animal and proposed in ANIMALS and score >= .75:
                result.update(status='reclassified', label=proposed)
            # Unrelated object disagreements remain uncertain, not forced into
            # the classifier's label. Many COCO classes are absent in ImageNet.
            return result
        except Exception:
            self.error = 'Secondary classifier could not be loaded or run.'
            result['status'] = 'unavailable'
            return result
