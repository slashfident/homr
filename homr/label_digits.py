"""Keep a verified section index out of the fingering template search."""

import cv2
import numpy as np

from homr.section_marks import _index
from homr.type_definitions import NDArray


def hide_label_index(image: NDArray, box: NDArray, label: str, unit: float) -> NDArray:
    """Hide only the raised numeral from section_label on a private digit-search copy."""
    if not label.endswith(("¹", "²")):
        return image
    x, y = box.min(axis=0)
    right, bottom = box.max(axis=0)
    left = max(0, round(x - 0.4 * unit))
    top = max(0, round(y - 0.4 * unit))
    # Use the same margin as section_label. OCR can end at the last capital.
    region = np.s_[top : round(bottom + 0.2 * unit), left : round(right + 1.4 * unit)]
    crop = image[region]
    if not crop.size:
        return image
    _, labels, stats, _ = cv2.connectedComponentsWithStats((crop < 160).astype(np.uint8))
    matches = [
        i
        for i, (sx, sy, w, h, _) in enumerate(stats[1:].tolist(), 1)
        if 0.9 * unit < h < 1.6 * unit
        and 0.4 * h < w < 0.92 * h
        and abs(left + sx + w / 2 - right) < 1.6 * unit
        and top + sy + h / 2 < (y + bottom) / 2
        and _index(labels[sy : sy + h, sx : sx + w] == i) == label[-1]
    ]
    if len(matches) != 1:
        return image
    result = image.copy()
    result[region][labels == matches[0]] = 255
    return result
