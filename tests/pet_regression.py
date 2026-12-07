"""Real inference check for a supplied pet photograph; no mock predictions."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from detection import ModelManager, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--cats', type=int, required=True)
    parser.add_argument('--dogs', type=int, required=True)
    args = parser.parse_args()
    with Image.open(args.image) as source:
        image = source.convert('RGB')
    result = ModelManager().detect(image)
    assert result['object_counts'] == {'cat': args.cats, 'dog': args.dogs}, result['object_counts']
    report = {key: value for key, value in result.items() if key != 'processed_image'}
    (ROOT/'results/pet_regression.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
