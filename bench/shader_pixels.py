"""Collect raw glyph pixels in a fresh process for each experimental build."""

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import skia

from bench.glyph_atlas import locate, texture
from kinescript import Scene
from kinescript.render import Renderer, _text_font


def capture(reset=False):
    scene = Scene(dict(canvas=dict(w=900, h=420, fps=30, duration=1),
                       layers=[dict(id="a", type="text", text="a", dur=1)]))
    r = Renderer(scene, backend="gpu")
    if r.gr is None:
        raise RuntimeError("GPU required")
    tf = skia.Typeface.MakeFromFile("kinescript/fonts/KinescriptSans-Bold.ttf")
    if tf is None:
        raise RuntimeError("Missing font")

    def draw(s, size):
        c = r.surface.getCanvas()
        c.clear(skia.ColorBLACK)
        c.drawString(s, 100.3, 310.25, _text_font(tf, size), skia.Paint(Color=skia.ColorWHITE))
        if not r.surface.readPixels(r.info, r.buf, r.w * 4):
            raise RuntimeError("GPU readback failed")
        return r.buf.copy()

    out = {}
    blocks = {}
    for size in (120, 256, 260):
        for target in ("288", "822", "175"):
            for prefix in ("", "abc", "8", "01234567"):
                r.gr.freeGpuResources()
                if prefix:
                    draw(prefix, size)
                    if reset:
                        r.gr.freeGpuResources()
                out[f"{size}_{target}_{prefix}"] = draw(target, size)
                # A partial reset can retain unrelated texels. Only shader probes
                # require a translated block in a clean atlas.
                if not reset and size in (256, 260) and target == "288" and prefix in ("", "abc"):
                    a = texture()  # requires 2048 x 2048 R8
                    if not prefix:
                        y, x = np.nonzero(a)
                        blocks[size] = a[:y.max()+1, :x.max()+1].copy()
                    elif locate(a, blocks[size]) != 275:
                        raise RuntimeError("Unexpected glyph placement")
    return out


def validate_mode(mode, env, reset):
    if mode not in ("release", "base", "ctrl", "s", "p", "u", "b", "w", "y", "r"):
        raise ValueError("Use sh-MODE.npz")
    if env != (mode if len(mode) == 1 else "") or reset != (mode == "r"):
        raise ValueError(f"Wrong environment or reset flag for {mode}")


def save(path, reset):
    mode = path.stem.removeprefix("sh-")
    env = os.environ.get("SKIA_TEST_MODE", "")
    validate_mode(mode, env, reset)
    module = Path(skia.__file__).resolve()
    meta = dict(mode=mode, env=env, reset=reset, module=str(module),
                sha256=hashlib.sha256(module.read_bytes()).hexdigest(), version=skia.__version__)
    frames = capture(reset)
    np.savez_compressed(path, metadata=json.dumps(meta), **frames)


def compare(cold, displaced, width_only, sample_only):
    """Count RGBA pixel differences and check the signed channel residual."""
    if any(x.dtype != np.uint8 or x.shape != cold.shape for x in
           (cold, displaced, width_only, sample_only)) or cold.ndim != 3 or cold.shape[-1] != 4:
        raise ValueError("Expected equally shaped uint8 RGBA frames")
    ref = cold.astype(np.int16)
    delta = displaced - ref
    width = width_only - ref
    sample = sample_only - ref

    def count(x):
        return int(np.any(x != 0, axis=2).sum())

    return dict(changed=count(delta), width=count(width), sample=count(sample),
                overlap=int((np.any(width != 0, axis=2) & np.any(sample != 0, axis=2)).sum()),
                unexplained=count(delta - width - sample))


def report(folder):
    """Read named capture files and verify both controls before attribution."""
    identities = {}
    expected = {f"{size}_{target}_{prefix}" for size in (120, 256, 260)
                for target in ("288", "822", "175") for prefix in ("", "abc", "8", "01234567")}

    def read(name):
        with np.load(Path(folder) / f"sh-{name}.npz", allow_pickle=False) as z:
            if set(z.files) != expected | {"metadata"} or len(z.files) != len(expected)+1:
                raise ValueError(f"Incomplete capture {name}")
            meta = json.loads(z["metadata"].item())
            validate_mode(name, meta["env"], meta["reset"])
            identity = (meta["module"], meta["sha256"])
            if meta["mode"] != name or meta["version"] != "144.1":
                raise ValueError("Capture label or version mismatch")
            if name in ("release", "base", "ctrl"):
                if any(identity[1] == old[1] for old in identities.values()):
                    raise ValueError("Expected distinct builds")
            elif identity != identities["ctrl"]:
                raise ValueError("Wrong experimental module")
            identities[name] = identity
            frames = {key: z[key] for key in expected}
            if any(x.shape != (420, 900, 4) or x.dtype != np.uint8 for x in frames.values()):
                raise ValueError(f"Invalid frame in {name}")
            return frames

    ref = read("release")
    for control in ("base", "ctrl"):
        if any(not np.array_equal(x, ref[k]) for k, x in read(control).items()):
            raise ValueError(f"Baseline mismatch in {control}")
    shifted = read("p")
    restored = read("s")
    rows = {}
    for size in (256, 260):
        key = f"{size}_288_"
        rows[size] = compare(ref[key], ref[key+"abc"], shifted[key], restored[key+"abc"])
        row = rows[size]
        if not row["width"] or not row["sample"] or np.array_equal(restored[key+"abc"], ref[key+"abc"]):
            raise ValueError("Inactive shader intervention")
        if row["overlap"] or row["unexplained"]:
            raise ValueError("Effects overlap or signed channel differences do not add")
        if not row["changed"]:
            raise ValueError("Missing positive drift control")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--report":
        report(sys.argv[2])
        raise SystemExit
    if len(sys.argv) < 2:
        raise SystemExit("Expected output.npz or --report folder")
    print(Path(skia.__file__).resolve(), skia.__version__)
    if sys.argv[2:] not in ([], ["--reset"]):
        raise SystemExit("Usage: python -m bench.shader_pixels output.npz [--reset]")
    save(Path(sys.argv[1]), bool(sys.argv[2:]))
