"""Request validation tests; detector double must never run on invalid input."""
import io
import os
import struct
import tempfile
import time
import unittest
import zlib
from pathlib import Path
from unittest.mock import Mock
from jinja2 import FileSystemLoader
from PIL import Image
from app import create_app, MAX_IMAGE_BYTES
from categorization import categorize


class NoInference:
    def detect(self, *args):
        raise AssertionError('Invalid input reached inference')


class APITests(unittest.TestCase):
    def setUp(self):
        self.client = create_app(NoInference()).test_client()

    def test_dashboard(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'AI Object Detection System', response.data)

    def test_template_changes_are_reloaded(self):
        # A running local server must not mix cached HTML with newer scripts.
        app = create_app(NoInference())
        with tempfile.TemporaryDirectory() as folder:
            template = Path(folder) / 'index.html'
            template.write_text('First version', encoding='utf-8')
            app.jinja_loader = FileSystemLoader(folder)
            client = app.test_client()
            self.assertEqual(client.get('/').text, 'First version')
            template.write_text('Updated version', encoding='utf-8')
            updated_time = time.time() + 2
            os.utime(template, (updated_time, updated_time))
            self.assertEqual(client.get('/').text, 'Updated version')

    def test_missing_upload(self):
        self.assertEqual(self.client.post('/detect').status_code, 400)

    def test_corrupt_image(self):
        response = self.client.post('/detect', data={'image': (io.BytesIO(b'not an image'), 'bad.jpg')})
        self.assertEqual(response.status_code, 400)

    def test_extension(self):
        response = self.client.post('/detect', data={'image': (io.BytesIO(b'test'), 'bad.svg')})
        self.assertEqual(response.status_code, 400)

    def test_wrong_actual_format(self):
        image = io.BytesIO(); Image.new('RGB', (10, 10)).save(image, 'BMP'); image.seek(0)
        self.assertEqual(self.client.post('/detect', data={'image': (image, 'bad.png')}).status_code, 400)

    def test_camera_mpo_with_jpg_extension_uses_primary_picture(self):
        image = io.BytesIO()
        with Image.new('RGB', (40, 20), 'red') as primary, Image.new('RGB', (20, 40), 'blue') as secondary:
            primary.save(image, 'MPO', save_all=True, append_images=[secondary])
        image.seek(0)
        with Image.open(image) as check:
            self.assertEqual(check.format, 'MPO')
            self.assertEqual(check.n_frames, 2)
        manager = Mock()
        manager.detect.side_effect = ValueError('Inference reached')
        response = create_app(manager).test_client().post('/detect', data={'image': (io.BytesIO(image.getvalue()), 'camera.JPG')})
        self.assertEqual(response.get_json(), {'error': 'Inference reached'})
        prepared = manager.detect.call_args.args[0]
        self.assertEqual(prepared.size, (40, 20))
        red, _, blue = prepared.getpixel((20, 10))
        self.assertGreater(red, 200)
        self.assertLess(blue, 30)

    def test_oversize(self):
        response = self.client.post('/detect', data={'image': (io.BytesIO(b'x' * (32 * 1024 * 1024)), 'big.png')})
        self.assertEqual(response.status_code, 413)

    def test_image_over_30_mb(self):
        response = self.client.post('/detect', data={'image': (io.BytesIO(b'x' * (MAX_IMAGE_BYTES + 1)), 'big.png')})
        self.assertEqual(response.status_code, 413)
        self.assertIn('30 MB', response.get_json()['error'])
        response.request.input_stream.close()

    def test_image_exactly_30_mb_passes_upload_validation(self):
        image = io.BytesIO()
        Image.new('RGB', (10, 10)).save(image, 'PNG')
        # Valid PNG with padding exercises the byte limit without a huge bitmap.
        image.write(b'\0' * (MAX_IMAGE_BYTES - image.tell()))
        image.seek(0)
        manager = Mock()
        manager.detect.side_effect = ValueError('Inference reached')
        client = create_app(manager).test_client()
        response = client.post('/detect', data={'image': (image, 'large.png')})
        self.assertEqual(response.get_json(), {'error': 'Inference reached'})
        manager.detect.assert_called_once()
        response.request.input_stream.close()

    def test_invalid_confidence(self):
        for value in ['nan', 'inf', '0', 'abc', '1']:
            response = self.client.post('/detect', data={'image': (io.BytesIO(b''), 'test.png'), 'confidence': value})
            self.assertEqual(response.status_code, 400)

    def test_100_megapixel_photo_is_resized_before_inference(self):
        image = io.BytesIO()
        with Image.new('L', (10000, 10000), 128) as photo:
            photo.save(image, 'JPEG')
        image.seek(0)
        manager = Mock()
        manager.detect.side_effect = ValueError('Inference reached')
        response = create_app(manager).test_client().post('/detect', data={'image': (image, '100mp.jpg')})
        self.assertEqual(response.get_json(), {'error': 'Inference reached'})
        prepared = manager.detect.call_args.args[0]
        self.assertEqual(prepared.size, (2560, 2560))
        self.assertEqual(prepared.mode, 'RGB')
        response.request.input_stream.close()

    def test_above_100_megapixels_is_rejected(self):
        # A PNG header can exercise the resolution guard without allocating it.
        image = io.BytesIO()
        Image.new('RGB', (1, 1)).save(image, 'PNG')
        raw = bytearray(image.getvalue())
        raw[16:24] = struct.pack('>II', 10001, 10000)
        raw[29:33] = struct.pack('>I', zlib.crc32(raw[12:29]) & 0xffffffff)
        response = self.client.post('/detect', data={'image': (io.BytesIO(raw), 'too-large.png')})
        self.assertEqual(response.status_code, 400)
        self.assertIn('100 megapixel', response.get_json()['error'])

    def test_categories(self):
        for label, expected in [('person', 'Human'), ('cow', 'Animal'), ('giraffe', 'Animal'), ('cell phone', 'Non-living'), ('new custom class', 'Unknown')]:
            self.assertEqual(categorize(label), expected)


if __name__ == '__main__':
    unittest.main()
