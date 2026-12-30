import unittest
from concurrent.futures import ThreadPoolExecutor
from review_ui import INFERENCE_LOCK, gallery_bounds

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

class InferenceLockTests(unittest.TestCase):
    def test_serializes_shared_state(self):
        from threading import Barrier
        from time import sleep

        state = {"active": 0, "max": 0}
        barrier = Barrier(4)
        def fake_request():
            barrier.wait(timeout=5)
            with INFERENCE_LOCK:
                state["active"] += 1
                state["max"] = max(state["max"], state["active"])
                sleep(0.01)
                state["active"] -= 1
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: fake_request(), range(4)))
        self.assertEqual(state, {"active": 0, "max": 1})
