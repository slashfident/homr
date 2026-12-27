import unittest
from unittest.mock import Mock, patch

import numpy as np
from rapidocr.ch_ppocr_rec.typings import TextRecOutput
from rapidocr.utils.output import RapidOCROutput

from homr import title_detection as title


class TestTitle(unittest.TestCase):
    def test_centered_heading(self) -> None:
        box = np.array([[[10, 5], [56, 5], [56, 20], [10, 20]]])
        first = RapidOCROutput(boxes=box, txts=("ТРИ",))
        debug = Mock(original_image=np.zeros((100, 100), dtype=np.uint8), debug=False)
        for score, expected in [(0.99, "ТРИ ПЬЕСЫ"), (0.5, "ТРИ")]:
            second = TextRecOutput(txts=("ТРИ ПЬЕСЫ",), scores=[score])
            with (
                patch.object(title, "_reader"),
                patch.object(title, "_cyrillic", side_effect=[first, second]),
            ):
                self.assertEqual(title._detect_title_task(debug, Mock(min_y=40)), expected)
