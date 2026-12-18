"""Small synthetic frames test signed shader comparisons without requiring GL."""

import numpy as np
import pytest

from bench.shader_pixels import compare, report, validate_mode


def test_signed_additive_effects():
    cold = np.full((1, 3, 4), 128, np.uint8)
    width = cold.copy()
    sample = cold.copy()
    width[0, 0, :3] -= 1
    sample[0, 1, 3] += 2
    hot = width.copy()
    hot[0, 1] = sample[0, 1]
    assert compare(cold, hot, width, sample) == dict(
        changed=2, width=1, sample=1, overlap=0, unexplained=0)


def test_overlap_uses_pixels_and_detects_nonadditivity():
    cold = np.zeros((1, 1, 4), np.uint8)
    width = cold.copy()
    sample = cold.copy()
    width[0, 0, 0] = 255
    sample[0, 0, 1] = 1
    assert compare(cold, cold, width, sample)["overlap"] == 1
    assert compare(cold, cold, width, cold + 1)["unexplained"] == 1


@pytest.mark.parametrize("bad", [np.zeros((1, 2, 4), np.uint8), np.zeros((1, 1, 4))])
def test_invalid_frame(bad):
    cold = np.zeros((1, 1, 4), np.uint8)
    with pytest.raises(ValueError):
        compare(cold, cold, cold, bad)


@pytest.mark.parametrize("mode,env,reset", [
    ("p", "", False), ("ctrl", "r", False), ("r", "r", False),
    ("s", "shift", False), ("other", "", False), ("base", "", True),
])
def test_mislabeled_modes(mode, env, reset):
    with pytest.raises(ValueError):
        validate_mode(mode, env, reset)


def test_missing_frames(tmp_path):
    np.savez(tmp_path / "sh-release.npz", placeholder=np.zeros(1))
    with pytest.raises(ValueError, match="Incomplete"):
        report(tmp_path)
