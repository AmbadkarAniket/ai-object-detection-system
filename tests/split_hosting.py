"""Live HTTP cross-origin inference check using the real YOLO model."""
import functools
import http.server
import json
import shutil
import sys
import tempfile
import threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import requests
from werkzeug.serving import make_server
from app import create_app
from detection import ROOT


def main():
    with tempfile.TemporaryDirectory() as folder:
        preview = Path(folder) / 'frontend'
        shutil.copytree(ROOT / 'frontend', preview)
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(preview))
        website = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
        frontend_url = f'http://127.0.0.1:{website.server_port}'
        app = create_app()
        app.config['ALLOWED_ORIGINS'] = {frontend_url}
        backend = make_server('127.0.0.1', 0, app)
        backend_url = f'http://127.0.0.1:{backend.server_port}'
        (preview / 'config.js').write_text('window.OBJECT_DETECTOR_CONFIG = ' + json.dumps({'apiBaseUrl': backend_url, 'hosted': True}) + ';')
        servers = (website, backend)
        workers = [threading.Thread(target=s.serve_forever, daemon=True) for s in servers]
        for worker in workers:
            worker.start()
        try:
            session = requests.Session(); session.trust_env = False
            page = session.get(frontend_url, timeout=10)
            assert page.status_code == 200 and '{{' not in page.text and 'analysis server' in page.text
            assert 'stay on this computer' not in page.text
            for asset in ('config.js', 'script.js', 'style.css'):
                assert session.get(frontend_url + '/' + asset, timeout=10).status_code == 200
            headers = {'Origin': frontend_url}
            health = session.get(backend_url + '/health', headers=headers, timeout=60)
            assert health.status_code == 200 and health.headers['Access-Control-Allow-Origin'] == frontend_url
            preflight = session.options(backend_url + '/detect', headers={**headers, 'Access-Control-Request-Method': 'POST'}, timeout=10)
            assert preflight.status_code == 204
            with (ROOT / 'tests/assets/catdog.jpg').open('rb') as image:
                response = session.post(backend_url + '/detect', headers=headers, files={'image': ('catdog.jpg', image, 'image/jpeg')}, timeout=60)
            assert response.status_code == 200, response.text
            assert response.headers['Access-Control-Allow-Origin'] == frontend_url
            result = response.json()
            assert result['total'] > 0 and result['processed_image'].startswith('data:image/jpeg;base64,')
            blocked = session.get(backend_url + '/health', headers={'Origin': 'https://unapproved.example'}, timeout=10)
            assert blocked.status_code == 403
            report = {'frontend_status': page.status_code, 'health_status': health.status_code,
                      'preflight_status': preflight.status_code, 'detect_status': response.status_code,
                      'blocked_origin_status': blocked.status_code, 'objects': result['object_counts']}
            (ROOT / 'results/split_hosting.json').write_text(json.dumps(report, indent=2))
            print(json.dumps(report, indent=2))
        finally:
            for server in servers:
                server.shutdown(); server.server_close()
            for worker in workers:
                worker.join(timeout=5)


if __name__ == '__main__':
    main()
