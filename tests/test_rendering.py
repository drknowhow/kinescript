"""Rendering fixes: group fades with blended children, blends under a scene grade, motion blur at a layer's ends,
grain under motion blur, repeatable GPU models, boxes that hold the ink, check rules (hidden text, flashes, odd sizes,
glyphs), text in scripts the layer's font does not have, fades drawn without an offscreen layer, and blurred letters in
bounded layers."""
import subprocess

import numpy as np
import pytest
import skia

import kinescript as k
from kinescript import media
from kinescript.render import Renderer, _bidi_order, _fallback, _text_font, color_matrix
from kinescript.verify import check, probe


def scene(layers, **canvas):
    return {"canvas": dict({"w": 320, "h": 180, "fps": 30, "duration": 2}, **canvas), "layers": layers}


def _renderer(spec, backend="cpu", **kw):
    try:
        return Renderer(k.Scene(spec), backend=backend, **kw)
    except RuntimeError:
        pytest.skip("no GPU")


def _codes(res, code):
    return [i for i in res["issues"] if i["code"] == code]


# ---- B11: a group's opacity with blended children ---------------------------------------------------------------

@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_group_opacity_fades_blended_children_without_a_jump(backend):
    def centre(op):
        spec = scene([{"id": "g", "type": "group", "opacity": op, "children": [
            {"id": "c", "type": "rect", "x": 160, "y": 90, "w": 100, "h": 100, "fill": "#ff8000",
             "blend": "multiply"}]}], bg="#808080")
        return _renderer(spec, backend).frame(0)[90, 160, :3].astype(float)

    full, bg = centre(1.0), np.array([128.0, 128.0, 128.0])
    assert np.abs(full - [128, 64, 0]).max() <= 1  # multiply over grey
    for op in (0.999, 0.9989, 0.99, 0.5, 0.1):
        # Before: 0.999 drew (128,64,0) and 0.9989 (255,128,0), the child blending with nothing.
        assert np.abs(centre(op) - (bg + op * (full - bg))).max() <= 2, op


# ---- S2: a blend at the top level under a scene grade ----------------------------------------------------------

def _through_grade(frame, grade):
    """A straight-alpha frame put through the grade's colour matrix, as Skia applies it."""
    m = np.array(color_matrix(grade)).reshape(4, 5)
    return np.clip(frame / 255 @ m[:, :4].T + m[:, 4], 0, 1) * 255


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
@pytest.mark.parametrize("blend", ["multiply", "screen", "overlay", "difference", "color"])
def test_a_grade_keeps_top_level_blends_blending_with_the_background(backend, blend):
    layers = [{"id": "m", "type": "rect", "x": 160, "y": 90, "w": 100, "h": 100, "fill": "#808080", "blend": blend}]
    plain = _renderer(scene(layers, bg="#3080ff"), backend).frame(0).astype(float)
    for grade in ({"contrast": 1.0001}, {"contrast": 1.2, "saturate": 0.5}):
        graded = _through_grade(plain, grade)  # the frame without a grade, then the grade, background and all
        for blur in (None, {"samples": 4}):
            spec = dict(scene(layers, bg="#3080ff"), grade=grade, motionBlur=blur)
            # Before: under any grade the rect drew as its plain grey, (128,128,128) for multiply, not (24,64,128).
            assert np.abs(_renderer(spec, backend).frame(0) - graded).max() <= 2, (grade, blur)


def _lum(c):
    return c @ np.array([0.3, 0.59, 0.11])


def _set_lum(c, lum):
    """W3C compositing's SetLum, with its ClipColor."""
    c = c + (lum - _lum(c))
    lo, hi, mid = c.min(), c.max(), _lum(c)
    if lo < 0:
        c = mid + (c - mid) * mid / (mid - lo)
    if hi > 1:
        c = mid + (c - mid) * (1 - mid) / (hi - mid)
    return c


def _set_sat(c, sat):
    out, span = np.zeros(3), c.max() - c.min()
    if span > 0:
        out = (c - c.min()) * sat / span
    return out


W3C = {  # backdrop b, source s in 0..1, from the W3C compositing spec
    "hardLight": lambda b, s: np.where(s <= 0.5, b * 2 * s, b + (2 * s - 1) - b * (2 * s - 1)),
    "colorDodge": lambda b, s: np.where(b == 0, 0, np.where(s >= 1, 1, np.minimum(1, b / np.maximum(1e-9, 1 - s)))),
    "colorBurn": lambda b, s: np.where(b >= 1, 1, np.where(s <= 0, 0, 1 - np.minimum(1, (1 - b) / np.maximum(s, 1e-9)))),
    "exclusion": lambda b, s: b + s - 2 * b * s,
    "hue": lambda b, s: _set_lum(_set_sat(s, b.max() - b.min()), _lum(b)),
    "saturation": lambda b, s: _set_lum(_set_sat(b, s.max() - s.min()), _lum(b)),
    "luminosity": lambda b, s: _set_lum(b, _lum(s)),
}


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
@pytest.mark.parametrize("blend", list(W3C))
def test_the_newer_blend_modes_mix_as_the_w3c_formulas_do(backend, blend):
    b, s = np.array([48, 128, 255]) / 255, np.array([255, 160, 64]) / 255  # backdrop #3080ff, layer #ffa040
    layers = [{"id": "m", "type": "rect", "x": 160, "y": 90, "w": 100, "h": 100, "fill": "#ffa040", "blend": blend}]
    got = _renderer(scene(layers, bg="#3080ff"), backend).frame(0)[90, 160, :3].astype(float)
    assert np.abs(got - np.round(W3C[blend](b, s) * 255)).max() <= 2, (got, W3C[blend](b, s) * 255)


def test_displace_draws_alike_on_both_backends():
    spec = scene([{"id": "b", "type": "rect", "x": 160, "y": 90, "w": 160, "h": 80, "fill": "#ffffff",
                   "displace": {"amount": 6, "scale": 30, "speed": 1}}], bg="#000000")
    cpu, gpu = (_renderer(spec, b).frame(10)[..., :3].astype(int) for b in ("cpu", "gpu"))
    assert (np.abs(cpu - gpu) > 16).mean() < 0.002


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_a_grade_with_a_blend_on_a_see_through_canvas(backend):
    layers = [{"id": "m", "type": "rect", "x": 160, "y": 90, "w": 100, "h": 100, "fill": "#808080",
               "blend": "multiply"}]
    tone = {"contrast": 1.2, "saturate": 0.5}
    for bg in ("transparent", "#ff000080"):
        plain = _renderer(scene(layers, bg=bg), backend).frame(3).astype(float)
        got = _renderer(dict(scene(layers, bg=bg), grade=tone), backend).frame(3)
        seen = plain[..., 3] > 0
        # Before: over the half-red background the multiply drew grey, not about (128,64,64) graded.
        assert np.abs(got - _through_grade(plain, tone))[seen].max() <= 3, bg
        full = _renderer(dict(scene(layers, bg=bg), grade=dict(tone, vignette=0.6, grain=0.2)), backend).frame(3)
        assert np.array_equal(full[..., 3], plain[..., 3]), bg  # vignette and grain stay out of the alpha channel


# ---- B12, B13: motion blur at a layer's first and last frames, and grain ---------------------------------------

def test_motion_blur_keeps_a_layer_to_its_own_frames():
    spec = {"canvas": {"w": 64, "h": 36, "fps": 30, "duration": 2, "bg": "#ffffff"},
            "motionBlur": {"samples": 8, "shutter": 0.5},
            "layers": [{"id": "red", "type": "rect", "x": 32, "y": 18, "w": 64, "h": 36, "fill": "#ff0000",
                        "at": 1.0, "dur": 0.5}]}
    r = _renderer(spec)
    got = {n: tuple(int(v) for v in r.frame(n)[18, 32, :3]) for n in (29, 30, 44, 45)}
    # Before: (255,127,127) at frames 30 and 45, half strength at the first frame and one frame after the end.
    assert got == {29: (255, 255, 255), 30: (255, 0, 0), 44: (255, 0, 0), 45: (255, 255, 255)}


def test_motion_blur_starts_at_full_strength_on_frame_zero():
    spec = {"canvas": {"w": 64, "h": 36, "fps": 30, "duration": 1, "bg": "#000000"},
            "motionBlur": {"samples": 8, "shutter": 0.5},
            "layers": [{"id": "w", "type": "rect", "x": 32, "y": 18, "w": 64, "h": 36, "fill": "#ffffff"}]}
    assert tuple(_renderer(spec).frame(0)[18, 32, :3]) == (255, 255, 255)


def test_grain_is_as_strong_with_motion_blur():
    spec = {"canvas": {"w": 160, "h": 90, "fps": 30, "duration": 2, "bg": "#606060"}, "grade": {"grain": 0.3},
            "layers": [{"id": "r", "type": "rect", "x": 40, "y": 45, "w": 40, "h": 40, "fill": "#ff5a36"}]}
    plain = _renderer(spec).frame(20)[:, 80:, 0].astype(float)
    spec["motionBlur"] = {"samples": 8, "shutter": 0.5}
    blurred = _renderer(spec).frame(20)[:, 80:, 0].astype(float)
    # Before: std 5.86 against 8.35, grain added to every sub-frame and averaged away.
    assert blurred.std() == pytest.approx(plain.std(), rel=0.02)
    assert np.abs(blurred - plain).max() <= 1  # a still scene: the same frame


# ---- B10: models on the GPU -----------------------------------------------------------------------------------

def test_gpu_model_frames_are_repeatable():
    spec = scene([{"id": "m", "type": "model", "shape": "torus", "x": 150, "y": 90, "r": 50, "rotateX": "=T*40",
                   "rotateY": "=T*60", "fill": "#ff5a36", "metal": 0.4}], w=480, h=270, duration=4)
    r = _renderer(spec, "gpu")
    for n in (0, 15, 45, 90):
        first = r.frame(n).copy()
        for _ in range(3):  # 4x MSAA gave edge pixels one level apart between draws
            assert np.array_equal(first, r.frame(n)), n
        assert np.array_equal(first, _renderer(spec, "gpu").frame(n)), n


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_model_meshes_and_paints_kept_between_frames_follow_what_changes(backend):
    # Kept between frames: a primitive's mesh until its size changes, the pieces joined until one of them does,
    # and the GPU's shading paint until a material or the light does. Any frame comes out the same drawn in
    # order, out of order, or by a fresh renderer.
    spec = scene([{"id": "m", "type": "model", "shape": "sphere", "r": [[0, 30], [1, 60]], "x": 150, "y": 90,
                   "fill": [[0, "#ff5a36"], [1, "#4a7dff"]], "rotateY": "=T*60", "light": {"preset": "dramatic"},
                   "parts": [{"shape": "cube", "w": 30, "x": 75, "fill": "#e8e2d0", "bands": 3}]}])
    r = _renderer(spec, backend)
    got = [r.frame(n).copy() for n in (40, 5, 59, 5, 40)]
    assert np.array_equal(got[0], got[4]) and np.array_equal(got[1], got[3])
    assert not np.array_equal(got[0], got[1])
    for n, f in zip((40, 5, 59), got):
        assert np.array_equal(f, _renderer(spec, backend).frame(n)), n


def test_model_points_made_from_path_bytes_equal_point_make():
    from kinescript import render3d
    # This Skia writes paths as _path_bytes does, so models take the fast way to their skia.Points.
    assert render3d._WORD is not None
    xy = np.concatenate([np.random.default_rng(3).normal(0, 3000, (999, 2)), [[0.1, -0.0], [1e-20, 3e38]]])
    got = [(p.x(), p.y()) for p in render3d._points(xy)]
    assert got == [(p.x(), p.y()) for p in map(skia.Point.Make, xy[:, 0].tolist(), xy[:, 1].tolist())]


# ---- D25: boxes hold the ink, check rules -------------------------------------------------------------------------

@pytest.mark.parametrize("layer", [
    {"type": "rect", "x": 160, "y": 90, "w": 80, "h": 40, "fill": "#000000", "stroke": "#ffffff", "strokeWidth": 12},
    {"type": "rect", "x": 160, "y": 90, "w": 80, "h": 40, "stroke": "#ffffff", "strokeWidth": 10, "rotate": 30},
    {"type": "line", "x": 100, "y": 90, "points": [[0, 0], [120, 30]], "stroke": "#ffffff", "strokeWidth": 14},
    {"type": "arrow", "x": 80, "y": 90, "x1": 0, "y1": 0, "x2": 160, "y2": 0, "stroke": "#ffffff", "strokeWidth": 6},
    {"type": "circle", "x": 160, "y": 90, "r": 40, "fill": "#000000", "stroke": "#ffffff", "strokeWidth": 16},
    {"type": "path", "x": 160, "y": 90, "anchor": "center", "points": [[0, 0], [80, 40], [0, 60]],
     "stroke": "#ffffff", "strokeWidth": 10},
])
def test_boxes_hold_the_stroke(layer):
    r = Renderer(k.Scene(scene([dict(layer, id="s")], bg="#000000")), track=True, backend="cpu")
    buf = r.frame(15)
    ys, xs = np.nonzero(buf[..., :3].max(axis=2) > 8)
    ink = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    x0, y0, x1, y1 = r.boxes["s"]["rect"]
    # Before: the box was the geometry alone, half a stroke short on every side.
    assert x0 <= ink[0] + 1 and y0 <= ink[1] + 1 and x1 >= ink[2] - 1 and y1 >= ink[3] - 1, (ink, (x0, y0, x1, y1))
    assert x0 >= ink[0] - 3 and y0 >= ink[1] - 3 and x1 <= ink[2] + 3 and y1 <= ink[3] + 3, (ink, (x0, y0, x1, y1))


def test_probe_box_of_a_rect_takes_half_its_stroke():
    out = probe(scene([{"id": "r", "type": "rect", "x": 100, "y": 50, "w": 40, "h": 20, "stroke": "#ffffff",
                        "strokeWidth": 10}]), at=0.5)
    assert out["visible"]["r"]["rect"] == [75.0, 35.0, 125.0, 65.0]


def test_check_flags_text_under_a_later_opaque_layer():
    text = {"id": "t", "type": "text", "text": "Hidden", "x": 160, "y": 90, "size": 30, "fill": "#ffffff"}
    cover = {"id": "cover", "type": "rect", "x": 160, "y": 90, "w": 300, "h": 120, "fill": "#2a6df4"}
    res = check(scene([text, cover], bg="#101418"))
    hidden = _codes(res, "text-hidden")
    assert hidden and hidden[0]["layer"] == "t" and "'cover'" in hidden[0]["message"]
    assert not _codes(check(scene([cover, text], bg="#101418")), "text-hidden")  # a card under the text


def test_partial_occlusion_does_not_blame_foreground_for_contrast():
    text = {"id": "t", "type": "text", "text": "Title", "x": 160, "y": 90, "size": 30, "fill": "#222222"}
    front = {"id": "cover", "type": "rect", "x": 261, "y": 90, "w": 180, "h": 100, "fill": "#2255bb"}
    before = _codes(check(scene([text], bg="#000000")), "contrast")
    assert before and _codes(check(scene([text, front], bg="#000000")), "contrast") == before


def test_check_flags_a_one_word_flash_but_not_a_readable_line():
    flash = check(scene([{"id": "t", "type": "text", "text": "Now", "x": 160, "y": 90, "size": 30, "dur": 0.2}]))
    assert _codes(flash, "read-time") and "flash" in _codes(flash, "read-time")[0]["message"]
    four = check(scene([{"id": "t", "type": "text", "text": "four words right here", "x": 160, "y": 90, "size": 30,
                         "dur": 1.6}]))
    assert not _codes(four, "read-time")  # 1.6 s was flagged for being 12 ms short of 0.4 + 4 x 0.3
    two = check(scene([{"id": "t", "type": "text", "text": "Two words", "x": 160, "y": 90, "size": 30, "dur": 0.5}]))
    assert not _codes(two, "read-time")
    # A chip's highlighted state takes over from its plain one: the word was on screen all along.
    chip = {"type": "text", "text": "[laughs]", "x": 160, "y": 90, "size": 30}
    handover = check(scene([dict(chip, id="plain", dur=1.0), dict(chip, id="lit", at=1.0, dur=0.3)]))
    assert not _codes(handover, "read-time")
    alone = check(scene([dict(chip, id="lit", at=1.0, dur=0.3)]))
    assert _codes(alone, "read-time")


def test_check_does_not_note_a_shape_that_sweeps_across_the_canvas():
    # Off the canvas at its first and last sample only. Before, any sample off the canvas was noted.
    sweep = {"id": "wipe", "type": "rect", "x": "=-100+t*260", "y": 90, "w": 160, "h": 180, "fill": "#2a6df4"}
    assert not _codes(check(scene([sweep])), "offscreen")
    gone = {"id": "gone", "type": "rect", "x": -300, "y": 90, "w": 100, "h": 100, "fill": "#2a6df4"}
    assert _codes(check(scene([gone])), "offscreen")


# ---- A18: odd canvas sizes ------------------------------------------------------------------------------------

def test_check_notes_an_odd_canvas_size():
    res = check(scene([{"id": "r", "type": "rect", "x": 160, "y": 90, "w": 40, "h": 40}], w=321, h=181))
    odd = _codes(res, "odd-size")
    assert odd and odd[0]["level"] == "info" and "320x180" in odd[0]["message"] and "322x182" in odd[0]["fix"]
    assert res["ok"]
    assert not _codes(check(scene([{"id": "r", "type": "rect", "x": 160, "y": 90, "w": 40, "h": 40}])), "odd-size")


# ---- A17: characters the font does not have, shaping, direction ---------------------------------------------------

def _covered_by_fallback():
    style = skia.FontStyle(600, 5, skia.FontStyle.kUpright_Slant)
    for ch in ("ש", "世", "ж"):
        if _fallback(style, ord(ch)) is not None:
            return ch
    pytest.skip("no installed font found by the system fallback")


def test_text_draws_characters_the_font_lacks_with_a_system_font():
    ch = _covered_by_fallback()

    def draw(text):
        spec = scene([{"id": "t", "type": "text", "text": text, "x": 160, "y": 90, "size": 60, "fill": "#ffffff",
                       "font": "Space Grotesk"}], bg="#000000")
        return Renderer(k.Scene(spec), backend="cpu").frame(0).copy()

    tofu = draw("͸" * 3)
    got = draw(ch * 3)
    assert got[..., 0].max() > 200  # something draws
    assert not np.array_equal(got, tofu)  # and it is not the empty boxes


def test_bidi_order_of_words():
    ar = ["مرحبا", "بالعالم", "2026!"]
    order, rtl, ctx = _bidi_order(ar, True)
    assert order == [2, 1, 0] and rtl == [True, True, False]
    assert ctx[2] == (True, "R", "R")  # so the ! goes to the left of 2026, as a browser puts it
    mixed = ["Order:", "שלום", "עולם", "123", "done"]
    order, rtl, _ = _bidi_order(mixed, False)
    assert order == [0, 3, 2, 1, 4] and rtl == [False, True, True, False, False]
    assert _bidi_order(["abc", "def"], False)[0] == [0, 1]


def test_right_to_left_pieces_mirror_brackets_and_move_end_punctuation():
    r = Renderer(k.Scene(scene([{"id": "t", "type": "text", "text": "x"}])), backend="cpu")
    font = _text_font(r._typeface("Space Grotesk", 600, False), 40)
    pcs = r._pieces(font, "(שלום)!", True)
    assert pcs[0].text.startswith("!(") and pcs[-1].text.endswith(")")
    assert [p.text for p in r._pieces(font, "2026!", False, (True, "R", "R"))] == ["!2026"]
    assert r._pieces(font, "2026!", False) is None  # left-to-right text keeps drawString
    assert r._pieces(font, "plain text", False) is None


def test_check_warns_about_characters_no_font_has():
    res = check(scene([{"id": "t", "type": "text", "text": "box ͸ here", "x": 160, "y": 90, "size": 30}]))
    miss = _codes(res, "missing-glyph")
    assert miss and miss[0]["layer"] == "t" and "U+0378" in miss[0]["message"]
    assert not _codes(check(scene([{"id": "t", "type": "text", "text": "fine", "x": 160, "y": 90}])), "missing-glyph")


def test_check_warns_that_split_chars_unjoins_arabic():
    res = check(scene([{"id": "t", "type": "text", "text": "مرحبا", "x": 160, "y": 90,
                        "size": 30, "split": "chars"}]))
    assert _codes(res, "unjoined-letters")
    res = check(scene([{"id": "t", "type": "text", "text": "مرحبا", "x": 160, "y": 90,
                        "size": 30, "split": "words"}]))
    assert not _codes(res, "unjoined-letters")


def _need(ch, script):
    if _fallback(skia.FontStyle(600, 5, skia.FontStyle.kUpright_Slant), ord(ch)) is None:
        pytest.skip(f"no installed font has {script}")


def _ink(layer):
    """Where a layer drawn white on black covers, cut to its ink."""
    spec = scene([dict({"x": 160, "y": 90, "size": 50, "weight": 600, "fill": "#ffffff"}, **layer)], bg="#000000")
    on = Renderer(k.Scene(spec), backend="cpu").frame(0)[..., :3].max(-1) > 127
    ys, xs = np.nonzero(on)
    return on[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _within_a_pixel(a, b) -> float:
    """The smaller share of either ink that has the other's ink within a pixel of it."""
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])

    def share(p, q):
        grown, padded = np.zeros((h, w), bool), np.pad(q[:h, :w], 1)
        for dy in range(3):
            for dx in range(3):
                grown |= padded[dy:dy + h, dx:dx + w]
        return p[:h, :w][grown].sum() / p[:h, :w].sum()
    return min(share(a, b), share(b, a))


@pytest.mark.parametrize("text, ch, script", [("שלום", "ש", "Hebrew"), ("مرحبا", "م", "Arabic"),
                                              ("Hi שלום 42", "ש", "Hebrew"), ("É", "E", "Latin")])
def test_3d_text_is_shaped_as_a_text_layer_is(text, ch, script):
    _need(ch, script)
    solid = {"id": "m", "type": "model", "shape": "text", "text": text, "depth": 1, "light": "flat"}
    ref = _ink({"id": "t", "type": "text", "text": text})
    assert _within_a_pixel(_ink(solid), ref) > 0.97
    # letterSpacing draws each character on its own: unjoined, right to left text backwards, the mark not raised.
    assert _within_a_pixel(_ink(dict(solid, letterSpacing=0.01)), ref) < 0.9


def test_check_warns_about_3d_text_it_cannot_draw_as_written():
    _need("ש", "Hebrew")
    m = {"id": "m", "type": "model", "shape": "text", "text": "שלום", "x": 160, "y": 90, "size": 60, "depth": 10}
    assert not _codes(check(scene([m])), "unshaped-3d-text")
    spaced = _codes(check(scene([dict(m, letterSpacing=4)])), "unshaped-3d-text")
    assert len(spaced) == 1 and spaced[0]["message"].startswith("letterSpacing draws each character")
    # Each character named is one 3D text draws nothing for: a colour emoji font has no outlines (and with no emoji
    # font installed, missing-glyph names it).
    for text, cp in (("\U0001F600", "U+1F600"), ("❤️", "U+2764"), ("❤", "U+2764")):
        drawn = Renderer(k.Scene(scene([dict(m, text=text)], bg="#000000")), backend="cpu").frame(0)[..., :3].max()
        res = check(scene([dict(m, text=f"hi {text}")]))
        named = _codes(res, "unshaped-3d-text") + _codes(res, "missing-glyph")
        assert bool(named) == (drawn < 40), (text, drawn, named)
        assert not named or cp in named[0]["message"]


def test_text_in_other_scripts_is_pure_function_of_index():
    spec = scene([
        {"id": "a", "type": "text", "text": "مرحبا (שלום) 2026!",
         "x": "50%", "y": 50, "size": 28, "enter": {"name": "type", "dur": 1.5}, "caret": True},
        {"id": "b", "type": "text", "text": "a\U0001F600b é́ 世界", "x": "50%", "y": 120, "size": 28,
         "split": "chars", "enter": {"name": "rise", "stagger": 0.05}},
        {"id": "c", "type": "model", "shape": "text", "text": "مرحبا שָׁלוֹם é́", "x": "50%", "y": 155, "size": 28,
         "depth": 6, "rotateY": "=t * 30"},
    ])
    r = Renderer(k.Scene(spec), backend="cpu")
    seq = [r.frame(n).copy() for n in range(0, 40, 3)]
    alone = Renderer(k.Scene(spec), backend="cpu").frame(21)
    assert np.array_equal(seq[7], alone)


# ---- P2: the opacity of a layer drawn in one call goes in its paint ---------------------------------------------

@pytest.fixture(scope="module")
def pictures(tmp_path_factory):
    d = tmp_path_factory.mktemp("pictures")
    surf = skia.Surface(64, 48)
    c = surf.getCanvas()
    c.drawPaint(skia.Paint(Shader=skia.GradientShader.MakeLinear([(0, 0), (64, 48)], [0xFF00FF80, 0x40FF8000])))
    c.drawCircle(32, 24, 16, skia.Paint(AntiAlias=True, Color=0xFFFFFFFF))
    surf.makeImageSnapshot().save(str(d / "pic.png"), skia.kPNG)
    subprocess.run([media.FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=30", "-t", "1",
                    "-pix_fmt", "yuv420p", str(d / "clip.mp4")], check=True)
    return {"image": str(d / "pic.png"), "video": str(d / "clip.mp4")}


ZIGZAG = [[0, 0], [50, 130], [100, 0], [150, 130], [200, 0], [20, 60], [190, 70]]


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
@pytest.mark.parametrize("layer, one", [
    ({"type": "rect", "w": 120, "h": 70, "radius": 12, "fill": "#ff5a36"}, True),
    ({"type": "rect", "w": 120, "h": 70, "rotate": 20,
      "fill": {"linear": [[0, 0], [1, 0]], "stops": ["#ff0000", "#0000ff80"]}}, True),
    ({"type": "circle", "r": 50, "fill": {"radial": [0.5, 0.5, 0.6], "stops": ["#ffffff", "#00ff0000"]}}, True),
    ({"type": "ellipse", "w": 140, "h": 60, "fill": "#4a7dff80", "rotate": 20}, True),
    ({"type": "polygon", "r": 60, "sides": 5, "inner": 0.45, "fill": "#e8e2d0", "rotate": 10}, True),
    ({"type": "path", "points": [[0, 0], [120, 80], [0, 120], [140, 10], [60, 140]], "closed": True,
      "anchor": "center", "fill": "#b9f45d"}, True),
    ({"type": "rect", "w": 120, "h": 70, "fill": "#ffcc00", "enter": {"name": "wipe-right", "dur": 1}}, True),
    ({"type": "image", "src": "image", "w": 128, "h": 96, "radius": 16, "rotate": 8}, True),
    ({"type": "video", "src": "video", "w": 160, "h": 90, "radius": 10}, True),
    # Two draws that overlap, faded one by one, darken where they meet: 38 levels at 0.5 for the stroke over the fill.
    # A stroke thin enough to draw as a hairline does it on its own at every joint: 25 levels at 0.5 for the zigzag.
    ({"type": "path", "points": ZIGZAG, "anchor": "center", "stroke": "#000000", "strokeWidth": 1}, False),
    ({"type": "rect", "w": 120, "h": 70, "fill": "#000000", "stroke": "#ffffff", "strokeWidth": 12}, False),
    ({"type": "rect", "w": 120, "h": 70, "fill": "#ff5a36", "dimOutside": 0.5}, False),
    ({"type": "line", "points": [[-80, 0], [80, 0]], "strokeWidth": 7}, False),
    ({"type": "arrow", "x1": -80, "y1": 0, "x2": 80, "y2": 0, "strokeWidth": 6}, False),
    ({"type": "image", "src": "image", "w": 128, "h": 96, "stroke": "#ffffff", "strokeWidth": 6}, False),
])
def test_a_fading_layer_drawn_in_one_call_matches_its_offscreen_fade(backend, layer, one, pictures):
    layer = dict(layer, id="l", x=160, y=90)
    if layer.get("src") in pictures:
        layer["src"] = pictures[layer["src"]]
    bg = {"linear": [[0, 0], [1, 1]], "stops": ["#203040", "#d0c0a0"]}
    assert Renderer._one_draw(k.Scene(scene([layer])).by_id["l"]) == one
    for op in (0.85, 0.5, 0.2):
        alone = _renderer(scene([dict(layer, opacity=op)], bg=bg), backend).frame(15).astype(int)
        # The same layer at full opacity in a group at op: an offscreen layer faded as a whole, as it drew before.
        grouped = scene([{"id": "g", "type": "group", "opacity": op, "children": [layer]}], bg=bg)
        offscreen = _renderer(grouped, backend).frame(15).astype(int)
        assert np.abs(alone - offscreen).max() <= 3, op


# ---- P3: blurred letters in bounded layers ------------------------------------------------------------------------

BLUR_RISE = {"name": "rise+blur", "dur": 0.5, "stagger": 0.01, "dist": 20}


@pytest.mark.parametrize("layer, canvas, n", [
    # A line of bench/stress.py's text-split: at frame 57 its 79th letter, a t, sits on a subpixel boundary, and in a
    # layer bounded on all sides it was drawn a quarter of a pixel to the left (63 levels).
    ({"text": "checked **scene** agent written frames cue motion rendered layer render checked **scene** agent written",
      "x": 960, "y": 966, "size": 22, "at": 0.72, "enter": BLUR_RISE, "unitY": "=sin(T*4 + i*0.3)*3"},
     {"w": 1500, "h": 1000}, 57),
    ({"text": "Wavy **glyphs**", "x": 160, "y": 90, "size": 48, "italic": True, "stroke": "#4a7dff", "strokeWidth": 6,
      "enter": dict(BLUR_RISE, dur=1, stagger=0.06)}, {}, 12),
    ({"text": "sca**l**ed words", "x": 150.3, "y": 80.6, "size": 36, "split": "words", "unitScale": "=1 + i*0.2",
      "enter": dict(BLUR_RISE, dur=1, stagger=0.2), "exit": {"name": "track", "dur": 2}}, {}, 9),
])
def test_blurred_letters_match_their_unbounded_layer(layer, canvas, n, monkeypatch):
    spec = scene([dict({"id": "t", "type": "text", "split": "chars"}, **layer)], **canvas)
    bounds = []
    blur_bounds = Renderer._blur_bounds
    monkeypatch.setattr(Renderer, "_blur_bounds", lambda *a: bounds.append(blur_bounds(*a)) or bounds[-1])
    bounded = _renderer(spec).frame(n).astype(int)
    assert any(b is not None for b in bounds)  # the CPU bounds its blur layers; the GPU does not
    monkeypatch.setattr(Renderer, "_blur_bounds", lambda *a: None)
    assert np.array_equal(bounded, _renderer(spec).frame(n).astype(int))


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_wash_mixes_a_layer_toward_the_paper_whether_it_draws_once_or_in_a_layer(backend):
    """A rect draws in one call (the wash goes in its paint), a group in an offscreen layer: both mix the same way, and
    so does a keyed wash."""
    rect = {"id": "r", "type": "rect", "x": 40, "y": 40, "w": 80, "h": 80, "anchor": "topleft", "fill": "#3050c0"}
    for layer in (dict(rect, wash=0.5), {"id": "g", "type": "group", "wash": 0.5, "children": [rect]},
                  dict(rect, wash=[[0, 0], [1, 1]])):
        f = _renderer(scene([layer], bg="#fbefe2"), backend).frame(15)
        assert np.abs(f[80, 80, :3].astype(int) - (150, 160, 209)).max() <= 2, (layer["id"], f[80, 80])


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_every_part_of_a_path_shows_while_it_draws_on(backend):
    """skia-python's getSegment replaces the path it writes to, so of a path with several parts only the last showed
    until it was whole: the launch video's ruler came in as its last tick."""
    layer = {"id": "p", "type": "path", "d": "M40 40H280 M40 90H280 M40 140H280", "stroke": "#ffffff",
             "strokeWidth": 8, "cap": "butt", "enter": {"name": "draw", "dur": 1, "ease": "linear"}}
    f = _renderer(scene([layer], bg="#000000"), backend).frame(15)[..., 0]
    for y in (40, 90, 140):  # half way through, each part is drawn over its first half
        assert f[y, 100] > 250 and f[y, 220] < 5, (y, f[y, 100], f[y, 220])
