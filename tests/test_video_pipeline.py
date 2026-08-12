import unittest

import cv2
import numpy as np

from src.process_mps_video import compose_frame, scientific_map


class VideoPipelineTests(unittest.TestCase):
    def test_dashboard_composition_has_expected_geometry(self) -> None:
        beauty = np.zeros((108, 192, 3), dtype=np.float32)
        instrument = np.zeros((108, 192, 3), dtype=np.uint8)
        flux = np.linspace(0.0, 1.0, 24, dtype=np.float32)
        times = np.linspace(0.0, 30.0, 24, dtype=np.float32)

        frame = compose_frame(
            beauty, instrument, instrument, flux, 12, times, 0.94, 2.02, 14
        )
        self.assertEqual(frame.shape, (144, 256, 3))
        self.assertEqual(frame.dtype, np.uint8)

    def test_scientific_map_masks_non_disk_pixels(self) -> None:
        values = np.arange(16, dtype=np.float32).reshape(4, 4)
        mask = np.zeros((4, 4), dtype=bool)
        mask[1:3, 1:3] = True
        mapped = scientific_map(values, mask, 0.0, 15.0, cv2.COLORMAP_VIRIDIS)

        self.assertEqual(mapped.shape, (4, 4, 3))
        self.assertTrue(np.all(mapped[~mask] == np.array((3, 4, 8))))


if __name__ == "__main__":
    unittest.main()
