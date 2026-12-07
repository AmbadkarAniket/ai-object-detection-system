import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import animal_classifier
from categorization import categorize


class AnimalClassifierTests(unittest.TestCase):
    def test_missing_approval_keeps_existing_classifier(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(animal_classifier, 'APPROVAL', Path(folder) / 'missing.json'):
                self.assertIsNone(animal_classifier.load_approved(Path(folder) / 'base.pth'))

    def test_approval_is_bound_to_both_weight_files(self):
        import torch
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base, checkpoint, approval = root/'base.pth', root/'best.pt', root/'approval.json'
            base.write_bytes(b'backbone')
            data = {'names': [f'animal{i}' for i in range(90)],
                    'head': torch.nn.Linear(1024, 90).state_dict(),
                    'mean': torch.zeros(1024), 'std': torch.ones(1024),
                    'temperature': 1., 'threshold': .8}
            torch.save(data, checkpoint)
            record = {'approved': True, 'checkpoint_sha256': animal_classifier.sha(checkpoint),
                      'base_sha256': animal_classifier.sha(base)}
            approval.write_text(json.dumps(record))
            with patch.multiple(animal_classifier, CHECKPOINT=checkpoint, APPROVAL=approval):
                self.assertIsNotNone(animal_classifier.load_approved(base))
                base.write_bytes(b'different backbone')
                self.assertIsNone(animal_classifier.load_approved(base))
                base.write_bytes(b'backbone')
                checkpoint.write_bytes(b'changed checkpoint')
                self.assertIsNone(animal_classifier.load_approved(base))

    def test_animal_names_do_not_change_computer_mouse_category(self):
        self.assertEqual(categorize('mouse'), 'Non-living')
        self.assertEqual(categorize('mouse', animal_names=['mouse']), 'Animal')
        self.assertEqual(categorize('otter', animal_names=['otter']), 'Animal')


if __name__ == '__main__':
    unittest.main()
