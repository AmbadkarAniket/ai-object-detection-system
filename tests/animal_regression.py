"""Check actual API inference on a locally supplied mixed-animal photograph."""
import argparse
import base64
import io
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app import create_app
from detection import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--expect', nargs='+', required=True, help='Expected labels as name=count')
    args = parser.parse_args()
    expected = {name:int(count) for name,count in (item.rsplit('=',1) for item in args.expect)}
    response = create_app().test_client().post('/detect',data={
        'image':(io.BytesIO(args.image.read_bytes()),args.image.name)})
    result = response.get_json()
    assert response.status_code == 200, result
    report = {key:value for key,value in result.items() if key!='processed_image'}
    (ROOT/'results/mixed_animal_regression.json').write_text(json.dumps(report,indent=2))
    (ROOT/'results/mixed_animal_preview.jpg').write_bytes(base64.b64decode(result['processed_image'].split(',',1)[1]))
    print(json.dumps(report,indent=2))
    assert result['object_counts'] == expected, result['object_counts']
    assert result['total'] == sum(expected.values()) == result['category_counts']['Animal']


if __name__ == '__main__':
    main()
