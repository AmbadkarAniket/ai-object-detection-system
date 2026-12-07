"""Optional cat/dog crop checks; tentative predictions stay visibly uncertain."""
from pathlib import Path

WEIGHTS = Path(__file__).resolve().parent / 'weights/verification/efficientnet_v2_s.pth'
CAT_NAMES = {'tabby', 'tiger cat', 'Persian cat', 'Siamese cat', 'Egyptian cat'}


def pet_label(name, dog_names):
    if name in CAT_NAMES:
        return 'cat'
    if name in dog_names:
        return 'dog'
    return None


def decide(label, names, probabilities):
    """Require both views to name the same pet; do not hide weak evidence."""
    dog_names = set(names[151:269])
    assert names[151] == 'Chihuahua' and names[268] == 'Mexican hairless'
    proposals = [pet_label(names[int(values.argmax())], dog_names) for values in probabilities]
    average = probabilities.mean(0)
    raw_index = int(average.argmax())
    result = {'status': 'uncertain', 'label': label, 'classifier_label': None,
              'classifier_raw_label': names[raw_index],
              'classifier_raw_confidence': float(average[raw_index]),
              'source': 'imagenet_pet'}
    if proposals[0] is None or len(set(proposals)) != 1:
        return result
    proposed = proposals[0]
    indices = [i for i, name in enumerate(names) if pet_label(name, dog_names) == proposed]
    score = float(average[indices].sum())
    result.update(classifier_label=proposed, classifier_confidence=score)
    # These are conservative inference heuristics, not calibrated accuracy.
    # Lower scores may offer a tentative label, never a claim of agreement.
    if min(float(values.max()) for values in probabilities) >= .15 and score >= .20:
        result['label'] = proposed
    if score >= .75:
        result.update(status='matched' if proposed == label else 'reclassified', label=proposed)
    return result


class PetVerifier:
    def __init__(self):
        self.model = None
        self.error = None

    def verify(self, crop, label):
        if not WEIGHTS.is_file():
            return None
        try:
            import torch
            from PIL import ImageOps
            from torchvision import transforms as T
            from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights
            if self.model is None:
                weights = EfficientNet_V2_S_Weights.DEFAULT
                self.names = weights.meta['categories']
                self.transform = weights.transforms()
                self.full_transform = T.Compose([T.ToTensor(),
                    T.Normalize([.485, .456, .406], [.229, .224, .225])])
                self.model = efficientnet_v2_s(weights=None)
                self.model.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True))
                self.model.eval()
            if self.error:
                return {'status': 'unavailable', 'label': label, 'classifier_label': None,
                        'source': 'imagenet_pet'}
            # The padded view keeps the entire animal and its aspect ratio.
            full = ImageOps.pad(crop, (384, 384), color=(124, 116, 104))
            batch = torch.stack([self.transform(crop), self.full_transform(full)])
            with torch.inference_mode():
                probabilities = self.model(batch).softmax(1)
            return decide(label, self.names, probabilities)
        except Exception:
            self.error = 'Pet classifier could not be loaded or run.'
            return {'status': 'unavailable', 'label': label, 'classifier_label': None,
                    'source': 'imagenet_pet'}
