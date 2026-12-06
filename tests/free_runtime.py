"""Verify free-host inference without importing PyTorch."""
import io
import json
import os
import sys
from pathlib import Path

os.environ['INFERENCE_RUNTIME'] = 'onnx'
os.environ['MAX_DECODE_PIXELS'] = '12000000'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from app import create_app
from detection import ROOT


def main():
    client = create_app().test_client()
    assert client.get('/health').status_code == 200
    assert client.get('/model-info').get_json()['runtime'] == 'onnx'
    report = {}
    for name in ('catdog.jpg', 'cow-field.jpg'):
        path = ROOT / 'tests/assets' / name
        with path.open('rb') as stream:
            response = client.post('/detect', data={'image': (io.BytesIO(stream.read()), name)})
        assert response.status_code == 200, response.get_json()
        result = response.get_json()
        assert result['total'] == sum(result['object_counts'].values()) == sum(result['category_counts'].values())
        report[name] = result['object_counts']
    blank = io.BytesIO()
    Image.new('RGB', (640, 480), 'white').save(blank, 'PNG'); blank.seek(0)
    response = client.post('/detect', data={'image': (blank, 'blank.png')})
    assert response.status_code == 200 and response.get_json()['total'] == 0
    assert 'torch' not in sys.modules
    print(json.dumps({'runtime': 'onnx', 'torch_imported': False, 'results': report}, indent=2))


if __name__ == '__main__':
    main()
