import unittest
from unittest.mock import patch
from pathlib import Path
from PIL import Image
from pet_verification import PetVerifier, decide


class PetVerificationTests(unittest.TestCase):
    def setUp(self):
        import torch
        from torchvision.models import EfficientNet_V2_S_Weights
        self.torch = torch
        self.names = EfficientNet_V2_S_Weights.DEFAULT.meta['categories']

    def test_disagreeing_views_do_not_confirm_or_change_dog(self):
        values = self.torch.zeros(2, 1000)
        values[0, self.names.index('Persian cat')] = .9
        values[1, 151] = .9
        result = decide('dog', self.names, values)
        self.assertEqual(result['label'], 'dog')
        self.assertEqual(result['status'], 'uncertain')

    def test_tentative_cat_is_not_reported_as_verified_dog(self):
        values = self.torch.zeros(2, 1000)
        values[:, self.names.index('Persian cat')] = .3
        # Many dog breeds must not outweigh the leading cat class and
        # produce a false confirmed dog merely through aggregation.
        values[:, 151:269] = .005
        result = decide('dog', self.names, values)
        self.assertEqual(result['label'], 'cat')
        self.assertEqual(result['status'], 'uncertain')

    def test_strong_cat_agreement_can_correct_dog(self):
        values = self.torch.zeros(2, 1000)
        values[:, self.names.index('Persian cat')] = .9
        result = decide('dog', self.names, values)
        self.assertEqual(result['label'], 'cat')
        self.assertEqual(result['status'], 'reclassified')

    def test_absent_optional_weights_keep_existing_path(self):
        with patch('pet_verification.WEIGHTS', Path('missing-test-pet-weights.pth')):
            self.assertIsNone(PetVerifier().verify(Image.new('RGB', (32, 32)), 'cat'))


if __name__ == '__main__':
    unittest.main()
