"""Run real API inference on local COCO128 test fixtures. No fabricated results.
Download official coco128.zip and extract it under tests/assets first.
"""
import io
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from app import create_app
from detection import ROOT


def main():
    dataset = ROOT / 'tests/assets/coco128'
    labels = dataset / 'labels/train2017'
    cases = {
        'one_cow': lambda ids: ids.count(19) == 1,
        'cats_and_dogs': lambda ids: 15 in ids and 16 in ids,
        'human': lambda ids: 0 in ids,
        'vehicles': lambda ids: bool(set(ids) & {1, 2, 3, 5, 7}),
        'furniture_and_electronics': lambda ids: bool(set(ids) & {56, 57, 59, 60}) and bool(set(ids) & {62, 63, 64, 65, 66, 67}),
        'mixed_categories': lambda ids: 0 in ids and bool(set(ids) & set(range(14, 24))) and bool(set(ids) - {0} - set(range(14, 24))),
    }
    selected = {}
    for annotation in sorted(labels.glob('*.txt')):
        ids = [int(line.split()[0]) for line in annotation.read_text().splitlines() if line.strip()]
        for case, predicate in cases.items():
            if case not in selected and predicate(ids):
                selected[case] = dataset / 'images/train2017' / (annotation.stem + '.jpg')
    for case, filename in [('one_cow', 'cow-field.jpg'), ('cats_and_dogs', 'catdog.jpg')]:
        extra = ROOT / 'tests/assets' / filename
        if case not in selected and extra.is_file():
            selected[case] = extra
    report = {}
    client = create_app().test_client()
    for case in cases:
        if case not in selected:
            report[case] = {'status': 'fixture unavailable; not tested'}
            continue
        path = selected[case]
        response = client.post('/detect', data={'image': (io.BytesIO(path.read_bytes()), path.name)})
        data = response.get_json()
        assert response.status_code == 200, data
        assert data['total'] == len(data['detections']) == sum(data['object_counts'].values())
        assert sum(data['category_counts'].values()) == data['total']
        assert all(0 <= d['confidence'] <= 1 for d in data['detections'])
        report[case] = {'fixture': path.name, 'status': response.status_code,
                        'objects': data['object_counts'], 'categories': data['category_counts'],
                        'detections': data['detections']}
    blank = io.BytesIO()
    Image.new('RGB', (640, 480), 'white').save(blank, 'PNG')
    blank_bytes = blank.getvalue()
    response = client.post('/detect', data={'image': (io.BytesIO(blank_bytes), 'blank.png')})
    data = response.get_json()
    assert response.status_code == 200 and data['total'] == 0, data
    report['no_objects'] = {'status': 200, 'total': data['total'], 'message': data['message']}
    for selection in ('invalid', 'custom'):
        response = client.post('/detect', data={'image': (io.BytesIO(blank_bytes), 'blank.png'), 'model': selection})
        assert response.status_code == 400, response.get_json()
    assert client.get('/health').status_code == 200
    assert client.get('/model-info').get_json()['models']['pretrained']['loaded']
    destination = ROOT / 'results/real_inference.json'
    destination.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
