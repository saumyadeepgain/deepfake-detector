import unittest
from review_ui import gallery_bounds

class GalleryBoundsTests(unittest.TestCase):
    def test_empty_filter(self):
        self.assertIsNone(gallery_bounds(0))

    def test_single_and_small_gallery(self):
        for n in range(1, 5):
            self.assertEqual(gallery_bounds(n), (1, n, n))

    def test_larger_gallery(self):
        for n in [8, 9, 20, 21, 100]:
            low, high, default = gallery_bounds(n)
            self.assertTrue(low <= default <= high <= n)
            self.assertLessEqual(high, 20)

    def test_invalid(self):
        for n in [-1, 1.5, True, "3", None]:
            with self.assertRaises(ValueError):
                gallery_bounds(n)
