import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import detection


class ModelTests(unittest.TestCase):
    def test_unknown_selection(self):
        with self.assertRaisesRegex(ValueError, 'Choose'):
            detection.ModelManager().load('../../arbitrary.pt')

    def test_missing_pretrained(self):
        with patch.object(detection, 'PRETRAINED', Path('missing-test-weights.pt')):
            with self.assertRaisesRegex(ValueError, 'missing'):
                detection.ModelManager().load('pretrained')

    def test_custom_requires_approval(self):
        with patch.object(detection, 'custom_approved', return_value=False):
            with self.assertRaisesRegex(ValueError, 'evaluation'):
                detection.ModelManager().load('custom')

    def test_approval_is_bound_to_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base, custom, approval = root/'pretrained.pt', root/'best.pt', root/'approval.json'
            base.write_bytes(b'base'); custom.write_bytes(b'candidate')
            approval.write_text(json.dumps({'approved': True, 'pretrained_sha256': detection.fingerprint(base), 'custom_sha256': detection.fingerprint(custom)}))
            with patch.multiple(detection, PRETRAINED=base, CUSTOM=custom, APPROVAL=approval):
                self.assertTrue(detection.custom_approved())
                custom.write_bytes(b'changed')
                self.assertFalse(detection.custom_approved())


if __name__ == '__main__':
    unittest.main()
