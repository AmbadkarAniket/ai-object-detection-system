import unittest
from unittest.mock import patch
from PIL import Image
from verification import CropVerifier
from categorization import categorize


class VerificationTests(unittest.TestCase):
    def test_people_are_not_sent_to_imagenet_classifier(self):
        verifier = CropVerifier()
        with patch.object(verifier, 'load') as load:
            result = verifier.verify(Image.new('RGB', (20, 20)), [0, 0, 20, 20], 'person')
        self.assertEqual(result['status'], 'not_applicable')
        load.assert_not_called()

    def test_missing_classifier_does_not_claim_agreement(self):
        verifier = CropVerifier(enabled=False)
        result = verifier.verify(Image.new('RGB', (20, 20)), [0, 0, 20, 20], 'zebra', animal=True)
        self.assertEqual(result['status'], 'unavailable')
        self.assertEqual(result['label'], 'zebra')

    def test_extended_animal_categories(self):
        for label in ['tiger', 'lion', 'leopard']:
            self.assertEqual(categorize(label), 'Animal')


if __name__ == '__main__':
    unittest.main()
