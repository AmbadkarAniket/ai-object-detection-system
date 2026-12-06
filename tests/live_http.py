"""Run a real HTTP server and client within the same test process."""
import json
import sys
import threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import requests
from werkzeug.serving import make_server
from app import create_app
from detection import ROOT

server = make_server('127.0.0.1', 0, create_app())
thread = threading.Thread(target=server.serve_forever, daemon=True)
thread.start()
base = f'http://127.0.0.1:{server.server_port}'
try:
    session = requests.Session()
    session.trust_env = False
    for route in ('/', '/static/style.css', '/static/script.js', '/health', '/model-info'):
        response = session.get(base + route, timeout=30)
        assert response.status_code == 200, (route, response.text)
        print(route, response.status_code)
    with (ROOT / 'tests/assets/catdog.jpg').open('rb') as image:
        response = session.post(base + '/detect', files={'image': ('catdog.jpg', image, 'image/jpeg')}, timeout=60)
    data = response.json()
    assert response.status_code == 200 and data['total'] > 0
    print('/detect', response.status_code, data['object_counts'])
    (ROOT / 'results/live_http.json').write_text(json.dumps({'routes': 'passed', 'detect_status': response.status_code, 'objects': data['object_counts']}, indent=2))
finally:
    server.shutdown()
    thread.join(timeout=5)
