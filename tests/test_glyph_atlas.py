"""GPU-free checks for the atlas investigation."""

import numpy as np
import pytest

from bench import glyph_atlas as atlas


def test_locate_requires_exact_unique_block():
    block = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    image = np.zeros((3, 6), dtype=np.uint8)
    image[:2, 4:] = block
    assert atlas.locate(image, block) == 4
    image[1, 5] += 1
    with pytest.raises(RuntimeError, match="got 0"):
        atlas.locate(image, block)
    image[:2, :2] = image[:2, 4:] = block
    with pytest.raises(RuntimeError, match="got 2"):
        atlas.locate(image, block)


def test_changed_counts_pixels_including_alpha():
    a = np.zeros((2, 3, 4), dtype=np.uint8)
    b = a.copy()
    b[0, 0] = 255
    b[0, 1, 3] = 1
    assert atlas.changed(a, b) == 2


class Context:
    def freeGpuResources(self):
        pass

    resetGLTextureBindings = resetContext = freeGpuResources


def blank(*args):
    return np.zeros((1, 1, 4), dtype=np.uint8)


def test_screen_requires_reproduced_drift():
    with pytest.raises(RuntimeError, match="Invalid reset or drift"):
        atlas.screen(Context(), blank)


def test_screen_requires_stable_reset():
    gr = Context()
    previous = None

    def draw(text, size):
        nonlocal previous
        result = blank() + int(previous == "abc")
        previous = text
        return result

    with pytest.raises(RuntimeError, match="Invalid reset or drift"):
        atlas.screen(gr, draw)


def test_unstable_default():
    values = iter([blank(), blank() + 1])
    with pytest.raises(RuntimeError, match="Unstable default"):
        atlas.screen(Context(), lambda *args: next(values))


def test_same_offset_different_frame(monkeypatch):
    monkeypatch.setattr(atlas, "texture", lambda: np.ones((1, 1), dtype=np.uint8))
    frames = iter([blank(), blank(), blank() + 1])
    with pytest.raises(RuntimeError, match="Same placement"):
        atlas.trace(Context(), lambda *args: next(frames))
