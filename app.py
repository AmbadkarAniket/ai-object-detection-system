import io
import logging
import os
import warnings
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge
from detection import ModelManager

MAX_IMAGE_PIXELS = int(os.getenv('MAX_DECODE_PIXELS', '100000000'))
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
MAX_IMAGE_BYTES = 30 * 1024 * 1024


def create_app(manager=None):
    app = Flask(__name__)
    # Allow multipart form overhead in addition to a full 30 MB image.
    app.config['MAX_CONTENT_LENGTH'] = MAX_IMAGE_BYTES + 1024 * 1024
    # Keep HTML and JavaScript in sync after local interface updates.
    app.config['TEMPLATES_AUTO_RELOAD'] = True
    app.config['ALLOWED_ORIGINS'] = {
        origin.strip().rstrip('/') for origin in os.getenv('ALLOWED_ORIGINS', '').split(',')
        if origin.strip()
    }
    detector = manager or ModelManager()
    app.extensions['detector'] = detector

    @app.before_request
    def check_api_origin():
        if request.path not in {'/detect', '/health', '/model-info'}:
            return None
        origin = request.headers.get('Origin')
        if origin and origin != request.host_url.rstrip('/') and origin not in app.config['ALLOWED_ORIGINS']:
            return jsonify(error='This website is not allowed to use this backend.'), 403
        if request.method == 'OPTIONS':
            method = request.headers.get('Access-Control-Request-Method', 'GET')
            requested_headers = {h.strip().lower() for h in request.headers.get('Access-Control-Request-Headers', '').split(',') if h.strip()}
            if method not in {'GET', 'POST'} or requested_headers - {'content-type'}:
                return jsonify(error='Unsupported cross-origin request.'), 403
            return '', 204

    @app.get('/')
    def index():
        files = [Path(app.root_path) / relative for relative in
                 ('templates/index.html', 'static/script.js', 'static/style.css')]
        version = max(path.stat().st_mtime_ns for path in files)
        return render_template('index.html', asset_version=version,
                               hosted=os.getenv('HOSTED', '0') == '1')

    @app.get('/model-info')
    def model_info():
        return jsonify(detector.info())

    @app.get('/health')
    def health():
        try:
            detector.load('pretrained')
            return jsonify(status='ok', backend='running', model='ready')
        except ValueError as exc:
            return jsonify(status='degraded', backend='running', model='unavailable', error=str(exc)), 503

    @app.post('/detect')
    def detect():
        upload = request.files.get('image')
        if upload is None or Path(upload.filename or '').suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
            return jsonify(error='Upload a JPG, JPEG, or PNG image.'), 400
        try:
            threshold = float(request.form.get('confidence', '0.25'))
            if not 0.05 <= threshold <= 0.95:
                raise ValueError()
        except ValueError:
            return jsonify(error='Confidence must be between 0.05 and 0.95.'), 400
        try:
            raw = upload.read(MAX_IMAGE_BYTES + 1)
            if len(raw) > MAX_IMAGE_BYTES:
                return jsonify(error='Image exceeds the 30 MB upload limit.'), 413
            with warnings.catch_warnings():
                warnings.simplefilter('error', Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(raw)) as check:
                    # Some cameras save JPEG-compatible multi-picture (MPO)
                    # data with a .JPG extension. Analyze its primary frame.
                    if check.format not in {'JPEG', 'PNG', 'MPO'}:
                        raise ValueError(f'Unsupported image encoding: {check.format}')
                    check.verify()
                with Image.open(io.BytesIO(raw)) as source:
                    source.seek(0)
                    # JPEG draft decoding reduces memory use for large photos.
                    # Resize before EXIF/RGB copies, preserving the aspect ratio.
                    source.draft('RGB', (2560, 2560))
                    source.thumbnail((2560, 2560))
                    image = ImageOps.exif_transpose(source).convert('RGB')
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            return jsonify(error=f'Image resolution exceeds the {MAX_IMAGE_PIXELS / 1_000_000:g} megapixel server limit.'), 400
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            logging.warning('Image validation failed (%s): %s', type(exc).__name__, exc)
            return jsonify(error='Invalid image. Use a valid JPG or PNG.'), 400
        try:
            return jsonify(detector.detect(image, request.form.get('model', 'pretrained'), threshold))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except Exception:
            logging.exception('Inference failed')
            return jsonify(error='Analysis failed. Check the server log and model installation.'), 503

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return jsonify(error='Upload is too large. Choose an image up to 30 MB.'), 413

    @app.after_request
    def headers(response):
        origin = request.headers.get('Origin')
        if origin in app.config['ALLOWED_ORIGINS']:
            response.headers['Access-Control-Allow-Origin'] = origin
            response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
            response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
            response.headers['Access-Control-Max-Age'] = '600'
            response.vary.add('Origin')
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Cache-Control'] = 'no-store'
        response.headers['Content-Security-Policy'] = "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; object-src 'none'; base-uri 'self'"
        return response

    return app


app = create_app()

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
