import tempfile
import unittest
from pathlib import Path
import yaml
from PIL import Image
from dataset import validate_dataset


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for index, split in enumerate(('train', 'val', 'test')):
            (self.root / split / 'images').mkdir(parents=True)
            (self.root / split / 'labels').mkdir()
            Image.new('RGB', (20, 20), (index * 60, 10, 50)).save(self.root / split / 'images/a.png')
            (self.root / split / 'labels/a.txt').write_text('0 0.5 0.5 0.5 0.5')
        self.config = self.root / 'data.yaml'
        self.config.write_text(yaml.safe_dump({'path': str(self.root), 'train': 'train/images', 'val': 'val/images', 'test': 'test/images', 'names': ['cow']}))

    def test_valid(self):
        _, counts, digest = validate_dataset(self.config)
        self.assertEqual(counts, {'train': 1, 'val': 1, 'test': 1})
        self.assertEqual(len(digest), 64)

    def test_bad_annotations(self):
        label = self.root / 'train/labels/a.txt'
        for line in ['1 0.5 0.5 0.2 0.2', '0 nan 0.5 0.2 0.2', '0 0.1 0.1 0.8 0.8', '0 0.5', '0 0.5 0.5 0 0.5']:
            label.write_text(line)
            with self.assertRaises(ValueError):
                validate_dataset(self.config)

    def test_rounded_edge_annotation_is_accepted(self):
        # Six-decimal YOLO exports can round a box a fraction beyond an edge.
        (self.root / 'train/labels/a.txt').write_text('0 0.05 0.5 0.1000004 0.5')
        _, counts, _ = validate_dataset(self.config)
        self.assertEqual(counts['train'], 1)

    def test_missing_labels(self):
        (self.root / 'test/labels/a.txt').unlink()
        with self.assertRaises(ValueError):
            validate_dataset(self.config)

    def test_leakage(self):
        (self.root / 'test/images/a.png').write_bytes((self.root / 'train/images/a.png').read_bytes())
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            validate_dataset(self.config)


if __name__ == '__main__':
    unittest.main()
