import unittest
from expanded_detection import ExpandedAnimalDetector, remove_duplicates


class ExpandedDetectionTests(unittest.TestCase):
    def test_disabled_path_preserves_existing_result(self):
        rows = [{'label':'cat'}]
        self.assertIs(ExpandedAnimalDetector(enabled=False).augment(None,rows),rows)

    def test_contained_duplicate_parrot_boxes_count_once(self):
        rows = [{'label':'parrot','category':'Animal','confidence':.9,'box':[10,10,50,60]},
                {'label':'parrot','category':'Animal','confidence':.6,'box':[0,0,70,100]}]
        result = remove_duplicates(rows)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['box'],[10,10,50,60])

    def test_overlapping_different_animals_are_preserved(self):
        rows = [{'label':'ferret','category':'Animal','confidence':.8,'box':[10,10,70,150]},
                {'label':'rodent','category':'Animal','confidence':.9,'box':[15,110,80,155]}]
        self.assertEqual(len(remove_duplicates(rows)),2)


if __name__ == '__main__':
    unittest.main()
