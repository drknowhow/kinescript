"""Windows GL diagnostic. Run python -m bench.glyph_atlas from the repo root."""

import ctypes as ct
import json

import glfw
import numpy as np
import skia

from kinescript import Scene
from kinescript.render import Renderer, _text_font

SIZES = (120, 256, 260)
HISTORIES = ("", "a", "ab", "abc", "xyz", "cba")


def texture():
    """Read the bound R8 texture and check GL errors."""
    if not glfw.get_current_context():
        raise RuntimeError("No current GLFW context")
    gl = ct.windll.opengl32
    major, minor = ct.c_int(), ct.c_int()
    gl.glGetIntegerv(0x821B, ct.byref(major))
    gl.glGetIntegerv(0x821C, ct.byref(minor))
    if gl.glGetError() or (major.value, minor.value) < (4, 5):
        raise RuntimeError("Requires OpenGL 4.5 or newer")
    target = 0x0DE1  # GL_TEXTURE_2D
    value = ct.c_int()
    shape = []
    for attr in (0x1000, 0x1001, 0x1003):  # width, height, internal format
        gl.glGetTexLevelParameteriv(target, 0, attr, ct.byref(value))
        shape.append(value.value)
    if shape != [2048, 2048, 0x8229]:
        raise RuntimeError(f"Unexpected texture {shape}")
    for attr in (0x88ED, 0x0D02, 0x0D03, 0x0D04):  # pack buffer, row length, skips
        gl.glGetIntegerv(attr, ct.byref(value))
        if value.value or gl.glGetError():
            raise RuntimeError("Unsupported pixel pack state")
    addr = glfw.get_proc_address("glGetnTexImage")
    if not addr or addr in (1, 2, 3, -1, ct.c_void_p(-1).value):
        raise RuntimeError("Requires bounded GL texture readback")
    read = ct.WINFUNCTYPE(None, ct.c_uint, ct.c_int, ct.c_uint, ct.c_uint,
                          ct.c_int, ct.c_void_p)(addr)
    a = np.empty((2048, 2048), np.uint8)
    read(target, 0, 0x1903, 0x1401, a.nbytes, a.ctypes.data)  # RED, UNSIGNED_BYTE
    if gl.glGetError() or not a.any():
        raise RuntimeError("Texture readback failed")
    return a


def locate(a, block):
    """Require a unique horizontal translation of the full reference rectangle."""
    h, w = block.shape
    offsets = [i for i in range(a.shape[1] - w + 1)
               if np.array_equal(a[:h, i:i+w], block)]
    if len(offsets) != 1:
        raise RuntimeError(f"Expected one matching region, got {len(offsets)}")
    return offsets[0]


def changed(x, ref):
    return int(np.any(x != ref, axis=2).sum())


def trace(gr, draw):
    rows = []
    for size in SIZES:
        placements = {}
        block = ref = None
        for history in HISTORIES:
            gr.freeGpuResources()
            if history:
                draw(history, size)
            x = draw("288", size)
            a = texture()
            if not history:
                ref = x
                y, z = np.nonzero(a)
                block = a[:y.max()+1, :z.max()+1].copy()
                if max(block.shape) > 256:
                    raise RuntimeError("Cannot isolate the reference glyphs")
            if block is None or ref is None:
                raise RuntimeError("Missing reference")
            offset = locate(a, block)
            if offset in placements and changed(x, placements[offset]):
                raise RuntimeError("Same placement gave different pixels")
            placements[offset] = x
            rows.append([size, history, offset, changed(x, ref)])
    if not any(row[-1] for row in rows):
        raise RuntimeError("Inconclusive on this GPU: no drift")
    return rows


def boundaries(gr, draw):
    rows = []
    for size in (160, 161, 162, 163, 164, 180, 256, 260, 320, 322, 323, 324, 325):
        gr.freeGpuResources()
        ref = draw("288", size)
        counts = []
        for history in ("abc", "8", "01234567"):
            gr.freeGpuResources()
            draw(history, size)
            counts.append(changed(draw("288", size), ref))
        rows.append([size, *counts])
    return rows


def screen(gr, draw):
    results = {}
    for mode in ("default", "bindings", "context", "digits", "288", "full"):
        failures = []
        for size in SIZES:
            for target in ("288", "822", "175"):
                gr.freeGpuResources()
                ref = draw(target, size)
                for history in ("", "abc", "8", "01234567"):
                    gr.freeGpuResources()
                    if mode in ("digits", "288"):
                        draw("0123456789" if mode == "digits" else mode, size)
                    if history:
                        draw(history, size)
                    if mode == "bindings":
                        gr.resetGLTextureBindings()
                    elif mode == "context":
                        gr.resetContext()
                    elif mode == "full":
                        gr.freeGpuResources()
                    n = changed(draw(target, size), ref)
                    if n and mode == "default" and not history:
                        raise RuntimeError("Unstable default reference")
                    if n:
                        failures.append([size, target, history, n])
        results[mode] = failures
    if results["full"] or not results["default"]:
        raise RuntimeError("Invalid reset or drift control")
    return results


def main():
    scene = Scene(dict(canvas=dict(w=900, h=420, fps=30, duration=1),
                       layers=[dict(id="a", type="text", text="a", dur=1)]))
    r = Renderer(scene, backend="gpu")
    if r.gr is None:
        raise RuntimeError("Requires a GPU")
    tf = skia.Typeface.MakeFromFile("kinescript/fonts/KinescriptSans-Bold.ttf")
    if tf is None:
        raise RuntimeError("Missing bundled font")

    def draw(s, size):
        c = r.surface.getCanvas()
        c.clear(skia.ColorBLACK)
        c.drawString(s, 100.3, 310.25, _text_font(tf, size), skia.Paint(Color=skia.ColorWHITE))
        if not r.surface.readPixels(r.info, r.buf, r.w * 4):
            raise RuntimeError("Frame readback failed")
        return r.buf.copy()

    print(json.dumps(dict(skia=skia.__version__, trace=trace(r.gr, draw),
                          boundaries=boundaries(r.gr, draw),
                          failures=screen(r.gr, draw))))


if __name__ == "__main__":
    main()
