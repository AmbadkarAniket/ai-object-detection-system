"""Viewpoint-augmented transfer learning of animal names, not YOLO boxes."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import transforms as T
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from verification import WEIGHTS

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'results/animals90'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(logits, targets, count):
    prediction = logits.argmax(1)
    cm = torch.bincount(targets * count + prediction, minlength=count * count).reshape(count, count).float()
    precision = cm.diag() / cm.sum(0).clamp_min(1)
    recall = cm.diag() / cm.sum(1).clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-9)
    return {'accuracy': float((prediction == targets).float().mean()),
            'macro_precision': float(precision.mean()), 'macro_recall': float(recall.mean()),
            'macro_f1': float(f1.mean())}, cm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--views', type=int, default=2)
    parser.add_argument('--batch', type=int, default=32)
    args = parser.parse_args()
    if min(args.epochs, args.views, args.batch) < 1:
        parser.error('All numeric options must be positive.')
    torch.set_num_threads(4)
    torch.manual_seed(42); random.seed(42); np.random.seed(42)
    RUN.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / 'datasets/animals90/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    names, records = manifest['names'], manifest['records']
    assert len(names) == 90
    # Additional near-duplicate guard using 64-bit difference hashes. The
    # existing public test split takes precedence over training duplicates.
    seen, clean, excluded = [], [], []
    for row in sorted(records, key=lambda row: row['split'] != 'test'):
        with Image.open(ROOT / row['path']) as image:
            pixels = np.asarray(image.convert('L').resize((9, 8)))
            bits = pixels[:, 1:] > pixels[:, :-1]
            signature = int.from_bytes(np.packbits(bits).tobytes(), 'big')
        if any((signature ^ previous).bit_count() <= 2 for previous in seen):
            excluded.append(row['path']); continue
        seen.append(signature); clean.append(row)
    splits = {'train': [], 'val': [], 'test': [r for r in clean if r['split'] == 'test']}
    rng = random.Random(42)
    for class_id in range(len(names)):
        examples = sorted([r for r in clean if r['split'] == 'train' and r['class_id'] == class_id], key=lambda row: row['path'])
        rng.shuffle(examples)
        n_val = max(3, round(len(examples) * .2))
        assert len(examples) - n_val >= 10, f'Insufficient images for {names[class_id]}'
        splits['val'].extend(examples[:n_val]); splits['train'].extend(examples[n_val:])
        assert sum(r['class_id'] == class_id for r in splits['test']) >= 2
    (RUN / 'split_manifest.json').write_text(json.dumps({'source': manifest['source'], 'names': names,
        'splits': splits, 'near_duplicates_excluded': excluded}, indent=2))
    print('Validated splits:', {key: len(rows) for key, rows in splits.items()}, 'classes:', len(names), flush=True)
    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=None)
    model.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True)); model.eval()
    for parameter in model.parameters(): parameter.requires_grad = False
    normal = weights.transforms()
    augmented = T.Compose([T.RandomResizedCrop(224, scale=(.7, 1.0)), T.RandomHorizontalFlip(),
        T.RandomRotation(15), T.RandomPerspective(distortion_scale=.15, p=.4),
        T.ColorJitter(.15, .15, .1, .03), T.ToTensor(),
        T.Normalize([.485,.456,.406],[.229,.224,.225])])
    test_view = T.Compose([T.Resize(256), T.RandomRotation(15),
        T.RandomPerspective(distortion_scale=.15, p=1.0), T.CenterCrop(224),
        T.ToTensor(), T.Normalize([.485,.456,.406],[.229,.224,.225])])
    def encode(batch):
        features = model.avgpool(model.features(batch)).flatten(1)
        return model.classifier[:2](features)
    cache_path = RUN / 'features.pt'
    signature = sha(RUN / 'split_manifest.json') + sha(WEIGHTS) + str(args.views) + ':view-test-v1'
    if cache_path.exists():
        cache = torch.load(cache_path, weights_only=True)
        if cache.get('signature') != signature: cache = None
    else: cache = None
    if cache is None:
        cache = {'signature': signature}
        for split, rows in {**splits, 'test_view': splits['test']}.items():
            if split == 'test_view': torch.manual_seed(123)
            features, targets, tensors, labels = [], [], [], []
            repeats = args.views if split == 'train' else 1
            for view in range(repeats):
                for index, row in enumerate(rows):
                    with Image.open(ROOT / row['path']) as image:
                        transform = augmented if split == 'train' else (test_view if split == 'test_view' else normal)
                        tensors.append(transform(image.convert('RGB')))
                    labels.append(row['class_id'])
                    if len(tensors) == args.batch or index == len(rows)-1:
                        with torch.inference_mode(): features.append(encode(torch.stack(tensors)).clone())
                        targets.extend(labels); tensors, labels = [], []
                    if (index + 1) % 500 == 0: print(f'{split} view {view+1}: {index+1}/{len(rows)}', flush=True)
            cache[split] = (torch.cat(features).clone(), torch.tensor(targets))
            print('Features ready:', split, cache[split][0].shape, flush=True)
        torch.save(cache, cache_path)
    train_x, train_y = cache['train']; val_x, val_y = cache['val']; test_x, test_y = cache['test']
    # Scale using training features only; validation and test never fit it.
    mean, std = train_x.mean(0), train_x.std(0).clamp_min(.1)
    train_x=(train_x-mean)/std; val_x=(val_x-mean)/std; test_x=(test_x-mean)/std
    head = nn.Linear(train_x.shape[1], len(names))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=.01)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=.05)
    best, best_state, stale, history = -1, None, 0, []
    for epoch in range(args.epochs):
        head.train()
        permutation = torch.randperm(len(train_y))
        for ids in permutation.split(256):
            optimizer.zero_grad(); loss=loss_fn(head(train_x[ids]),train_y[ids]); loss.backward(); optimizer.step()
        head.eval()
        with torch.no_grad(): values,_=metrics(head(val_x),val_y,len(names))
        history.append({'epoch':epoch+1,**values})
        print('Epoch',epoch+1,'validation accuracy',round(values['accuracy'],4),flush=True)
        if values['accuracy'] > best:
            best=values['accuracy']; best_state=deepcopy(head.state_dict()); stale=0
        else: stale+=1
        if stale>=15: break
    head.load_state_dict(best_state);head.eval()
    with torch.no_grad():
        val_logits=head(val_x); test_logits=head(test_x)
        temperatures=[.5,.75,1.,1.5,2.,3.]
        temperature=min(temperatures,key=lambda t:float(nn.functional.cross_entropy(val_logits/t,val_y)))
        val_prob=val_logits.div(temperature).softmax(1)
        confidence, prediction=val_prob.max(1)
        candidates=[]
        for threshold in [.5,.6,.7,.75,.8,.85,.9]:
            accepted=confidence>=threshold
            coverage=float(accepted.float().mean())
            precision=float((prediction[accepted]==val_y[accepted]).float().mean()) if accepted.any() else 0.
            if coverage>=.2 and precision>=.9: candidates.append((coverage,threshold))
        threshold=max(candidates)[1] if candidates else .9
        test_metrics,cm=metrics(test_logits,test_y,len(names))
        view_x, view_y = cache['test_view']
        view_metrics,_=metrics(head((view_x-mean)/std),view_y,len(names))
        test_confidence,test_prediction=test_logits.div(temperature).softmax(1).max(1)
        accepted=test_confidence>=threshold
        coverage=float(accepted.float().mean())
        accepted_precision=float((test_prediction[accepted]==test_y[accepted]).float().mean()) if accepted.any() else 0.
    approved=bool(candidates) and test_metrics['accuracy']>=.65 and test_metrics['macro_f1']>=.6 and accepted_precision>=.85 and coverage>=.15 and view_metrics['accuracy']>=.5
    checkpoint={'names':names,'head':best_state,'mean':mean,'std':std,'temperature':temperature,'threshold':threshold}
    output=RUN/'best.pt';torch.save(checkpoint,output)
    np.savetxt(RUN/'confusion_matrix.csv',cm.numpy(),delimiter=',',fmt='%d')
    report={'approved':approved,'source':manifest['source'],'source_manifest_sha256':sha(manifest_path),
        'checkpoint_sha256':sha(output),'base_sha256':sha(WEIGHTS),'classes':names,
        'split_counts':{key:len(rows) for key,rows in splits.items()},'epochs_completed':len(history),
        'augmentation':{'training_views':args.views,'rotation_degrees':15,'perspective_distortion':.15,'horizontal_flip':True},
        'best_validation_accuracy':best,'test':test_metrics,'synthetic_view_test':view_metrics,'acceptance_threshold':threshold,
        'accepted_test_precision':accepted_precision,'accepted_test_coverage':coverage,
        'policy':{'min_accuracy':.65,'min_macro_f1':.6,'min_accepted_precision':.85,'min_coverage':.15,'min_synthetic_view_accuracy':.5},
        'history':history}
    (RUN/'evaluation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({key:value for key,value in report.items() if key not in {'history','classes'}},indent=2),flush=True)
    print('Candidate checkpoint:',output,'Approved:',approved,flush=True)


if __name__ == '__main__': main()
