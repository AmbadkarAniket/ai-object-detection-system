import unittest
from unittest.mock import Mock
from app import create_app


class HostingTests(unittest.TestCase):
    def setUp(self):
        self.manager = Mock()
        self.manager.info.return_value = {'default': 'pretrained'}
        self.app = create_app(self.manager)
        self.origin = 'https://object-detector.example.vercel.app'
        self.app.config['ALLOWED_ORIGINS'] = {self.origin}
        self.client = self.app.test_client()

    def test_allowed_website_receives_cors_headers(self):
        response = self.client.get('/model-info', headers={'Origin': self.origin})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['Access-Control-Allow-Origin'], self.origin)
        self.assertIn('Origin', response.headers['Vary'])
        self.assertNotIn('Access-Control-Allow-Credentials', response.headers)

    def test_unknown_website_is_rejected(self):
        response = self.client.get('/model-info', headers={'Origin': self.origin + '.evil.example'})
        self.assertEqual(response.status_code, 403)
        self.assertNotIn('Access-Control-Allow-Origin', response.headers)
        self.manager.info.assert_not_called()

    def test_upload_preflight(self):
        response = self.client.options('/detect', headers={
            'Origin': self.origin, 'Access-Control-Request-Method': 'POST',
            'Access-Control-Request-Headers': 'content-type'})
        self.assertEqual(response.status_code, 204)
        self.assertEqual(response.headers['Access-Control-Allow-Origin'], self.origin)

    def test_unsupported_preflight(self):
        response = self.client.options('/detect', headers={
            'Origin': self.origin, 'Access-Control-Request-Method': 'DELETE'})
        self.assertEqual(response.status_code, 403)

    def test_validation_errors_can_be_read_by_frontend(self):
        response = self.client.post('/detect', headers={'Origin': self.origin})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.headers['Access-Control-Allow-Origin'], self.origin)
        self.assertIn('error', response.get_json())

    def test_same_origin_local_use_still_works(self):
        response = self.client.get('/model-info', headers={'Origin': 'http://localhost'})
        self.assertEqual(response.status_code, 200)


if __name__ == '__main__':
    unittest.main()
