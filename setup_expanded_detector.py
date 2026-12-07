"""Prepare a local YOLO-World candidate; preparation does not activate it."""
import argparse
import json
import shutil
from pathlib import Path
from detection import ROOT

SOURCE_URL = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt'
EXTRA_ANIMALS = ['rabbit', 'ferret', 'rat', 'guinea pig', 'budgerigar', 'parakeet']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/expanded_animals.pt')
    parser.add_argument('--activate', action='store_true', help='Install locally after reviewing regression results.')
    args = parser.parse_args()
    import torch
    import clip
    from ultralytics import YOLOWorld
    torch.set_num_threads(4)
    cache = ROOT/'results/expanded_setup'
    cache.mkdir(parents=True, exist_ok=True)
    base = cache/'yolov8s-worldv2.pt'
    if not base.is_file():
        torch.hub.download_url_to_file(SOURCE_URL, str(base))
    model = YOLOWorld(str(base))
    animals = json.loads((ROOT/'weights/animals90/approval.json').read_text())['classes']
    names = list(dict.fromkeys(list(model.names.values()) + animals + EXTRA_ANIMALS))
    encoder, _ = clip.load('ViT-B/32', device='cpu', download_root=str(cache/'clip'))

    class LocalTextEncoder(torch.nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder

        def tokenize(self, text):
            return clip.tokenize(text)

        def encode_text(self, text):
            with torch.no_grad():
                features = self.encoder.encode_text(text).float()
                return features / features.norm(dim=-1, keepdim=True)

    model.model.clip_model = LocalTextEncoder(encoder)
    model.set_classes(names)
    # Only baked text features stay in the saved model. Loading it never
    # downloads a text encoder or installs tokenizer packages.
    model.model.clip_model = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.output))
    if args.activate:
        from expanded_detection import DIRECTORY, RECORD, sha
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.output, DIRECTORY/'world.pt')
        shutil.copy2(cache/'clip/ViT-B-32.pt', DIRECTORY/'ViT-B-32.pt')
        classifier_names = list(dict.fromkeys(names+['computer mouse']))
        tokens = clip.tokenize(['a photo of a '+name for name in classifier_names])
        with torch.no_grad():
            features = torch.cat([encoder.encode_text(batch).float() for batch in tokens.split(64)])
            features = features/features.norm(dim=-1,keepdim=True)
        torch.save({'names':classifier_names,'features':features,
                    'animals':list(dict.fromkeys(animals+EXTRA_ANIMALS+['bird','giraffe','rodent']))},
                   DIRECTORY/'text_features.pt')
        RECORD.write_text(json.dumps({'enabled':True,'method':'pretrained zero-shot proposals and crop classification',
            'source':SOURCE_URL,'sha256':{name:sha(DIRECTORY/name)
                for name in ['world.pt','ViT-B-32.pt','text_features.pt']}},indent=2))
        print('Installed local expanded animal detection:', DIRECTORY)
    print('Prepared candidate:', args.output)
    print('Vocabulary entries:', len(names))
    if not args.activate:
        print('Not activated. Evaluate detections and existing regression cases first.')


if __name__ == '__main__':
    main()
