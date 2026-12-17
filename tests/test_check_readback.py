"""Rectangle readbacks for the text warnings in verify.check."""

import pytest

from kinescript import verify


def _warnings(*layers):
    canvas = dict(w=480, h=240, fps=30, duration=2, bg="#000000")
    result = verify.check({"canvas": canvas, "layers": list(layers)})
    assert result["ok"], result["issues"]
    return [(i["level"], i["code"], i["layer"], i["from"], i["message"])
            for i in result["issues"] if i["code"] in ("contrast", "text-hidden")]


@pytest.fixture
def reads(monkeypatch):
    boxes = []
    pixels = verify._pixels

    def record(r, box):
        left, top, right, bottom = box
        patch = pixels(r, box)
        assert patch.shape[:2] == (bottom - top, right - left)
        assert 0 < (right - left) * (bottom - top) < r.w * r.h // 4
        boxes.append(tuple(box))
        return patch

    monkeypatch.setattr(verify, "_pixels", record)
    return boxes


def test_mask_limits_contrast_to_visible_side_of_text(reads):
    plate = dict(id="plate", type="rect", x=180, y=120, w=120, h=100, fill="#cccccc")
    window = dict(id="window", type="rect", x=210, y=120, w=60, h=80, fill="#ffffff")
    word = dict(id="word", type="text", text="HELLO", x=240, y=120, size=40,
                fill="#ffffff", mask="window")
    assert _warnings(plate, window, word) == [
        ("warning", "contrast", "word", 1.2,
         "contrast against what is behind it is 1.6:1 (want 4.5:1); it overlaps 'plate'")
    ]
    assert _warnings(plate, dict(window, x=270), word) == []
    assert len(reads) == 2


def _label(**kwargs):
    return dict(id="label", type="text", text="Title", x=320, y=120, size=30,
                fill="#ffffff", **kwargs)


def _cover(x: int | list[list[float]] = 320):
    return dict(id="cover", type="rect", x=x, y=120, w=180, h=100, fill="#2255bb")


HIDDEN = ("warning", "text-hidden", "label", 1.2,
          "text is covered by 'cover', a later layer drawn on top of it: none of it shows at 1.20s")


def test_partial_occlusion_preserves_contrast_warning(reads):
    label = dict(_label(), fill="#222222")
    baseline = _warnings(label)
    assert baseline == [
        ("warning", "contrast", "label", 1.2,
         "contrast against what is behind it is 1.3:1 (want 4.5:1)")
    ]
    assert _warnings(label, _cover(x=421)) == baseline
    assert len(reads) == 5


def test_boxed_text_only_needs_pixels_when_possibly_covered(reads):
    label = _label(box={"fill": "#222222", "pad": [4, 8]})
    assert _warnings(label) == []
    assert reads == []
    assert _warnings(label, _cover()) == [HIDDEN]
    assert len(reads) == 4
    assert len(set(reads)) == 1


def test_same_time_counters_leave_full_draw_boxes_for_hidden_check(reads):
    # Each stop_at draw omits the next layer and the cover from its boxes.
    counters = [dict(id=f"count{i}", type="counter", value=42, x=80, y=y,
                     size=28, fill="#ffffff") for i, y in enumerate((60, 160))]
    assert _warnings(*counters, _label(), _cover()) == [HIDDEN]
    assert len(reads) == 6  # one background per counter, four comparisons for the label
    assert reads[0] != reads[1]
    assert len(set(reads[2:])) == 1


def test_pixel_read_failure_is_a_render_diagnostic(monkeypatch):
    def fail(*args):
        raise RuntimeError("could not read text pixels")

    monkeypatch.setattr(verify, "_pixels", fail)
    result = verify.check({"canvas": dict(w=480, h=240, fps=30, duration=2),
                           "layers": [_label(), _cover()]})
    assert not result["ok"]
    assert any(i["code"] == "render" and "could not read text pixels" in i["message"]
               for i in result["issues"])


def test_different_sample_time_refreshes_cover_position():
    early = dict(id="early", type="counter", value=42, x=80, y=40, size=28,
                 fill="#ffffff", dur=1)
    # At 0.6s the cover misses the label. At 1.2s it hides it completely.
    cover = _cover([[0, 110], [0.7, 110], [1.1, 320]])
    assert _warnings(early, _label(), cover) == [HIDDEN]
