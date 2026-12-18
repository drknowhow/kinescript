"""Measure a selective reset hypothesis against isolated GPU draws.

Diagnostic only. A literal font size is a proxy for risk, not a general
predictor of GPU rasterization. Scaling, fallback fonts and animated sizes
can move a glyph into or out of the affected range. Nested timing is
not resolved here. Timings cover I420 only. Exit 0 requires reproduced
drift and exact candidate hashes in both formats. Exit 1 means mismatch,
3 means no drift in at least one control, 4 means unstable reference.

    python -m bench.gpu_windows marketing/promo.json
    python -m bench.paired bench.gpu_windows:base bench.gpu_windows:window \
        -o times.json -- marketing/promo.json
"""
import argparse
import hashlib
import json
import random
import subprocess
import sys

import skia

from kinescript import load
from kinescript.render import Renderer


def windows(scene):
    spans = []
    for layer in scene.all_layers():
        size = layer.raw.get("size")
        if layer.type in ("counter", "text") and type(size) in (int, float) and size > 160:
            spans.append((layer.t_in, layer.t_out))
    return tuple(spans)


def indices(renderer, frames, mode, fmt):
    if mode == "base":
        yield from frames
        return
    if mode not in ("all", "window"):
        raise ValueError(mode)
    spans = windows(renderer.s) if mode == "window" else ()
    for n in frames:
        t = n / renderer.s.fps
        if mode == "all" or any(start <= t < end for start, end in spans):
            if fmt == "i420":
                renderer.gr.submit(skia.GrSyncCpu.kYes)
                renderer.gr.checkAsyncWorkCompletion()
            renderer.gr.freeGpuResources()
        yield n


def render(path, mode, fmt="i420", frames=None):
    scene = load(path)
    try:
        r = Renderer(scene, backend="gpu", even=True, alpha=False)
        if r.backend != "gpu" or r.gr is None:
            raise RuntimeError("audit requires an active GPU renderer")
        ns = indices(r, range(scene.frames) if frames is None else frames, mode, fmt)
        stream = r.frames_i420(ns) if fmt == "i420" else map(r.frame, ns)
        if frames is None:
            count = sum(1 for _ in stream)
            if count != scene.frames:
                raise RuntimeError("incomplete render")
            return {"frames": count, "backend": r.backend}
        return {str(n): hashlib.sha256(buf).hexdigest() for n, buf in zip(frames, stream, strict=True)}
    finally:
        scene.close()


def base(path):
    return render(path, "base")


def window(path):
    return render(path, "window")


def process(path, mode, fmt, frames):
    args = [sys.executable, "-m", "bench.gpu_windows", "--worker"]
    return json.loads(subprocess.check_output(args, input=json.dumps([path, mode, fmt, frames]), text=True))


def audit(path, count, fmt):
    order = list(range(count))
    shuffled = order.copy()
    random.Random(17).shuffle(shuffled)
    if shuffled == order:
        shuffled.reverse()
    reference = process(path, "all", fmt, order)
    mid = count // 2

    def compare(hashes):
        return [n for n in order if reference[str(n)] != hashes[str(n)]]

    return {
        "reference_repeat": compare(process(path, "all", fmt, order)),
        "base": compare(process(path, "base", fmt, order)),
        "window": compare(process(path, "window", fmt, order)),
        "repeat": compare(process(path, "window", fmt, order)),
        "shuffle": compare(process(path, "window", fmt, shuffled)),
        "chunks": compare({**process(path, "window", fmt, order[:mid]),
                           **process(path, "window", fmt, order[mid:])}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    args = parser.parse_args()
    scene = load(args.scene)
    try:
        count = scene.frames
        if count < 2:
            parser.error("need at least two frames")
        print("frames", count, "reset windows (seconds)", windows(scene))
    finally:
        scene.close()
    unstable = failed = inconclusive = False
    for fmt in ("rgba", "i420"):
        result = audit(args.scene, count, fmt)
        print(fmt, {key: len(value) for key, value in result.items()}, flush=True)
        unstable |= bool(result["reference_repeat"])
        failed |= any(result[k] for k in ("window", "repeat", "shuffle", "chunks"))
        inconclusive |= not result["base"]
    if unstable:
        print("Unstable isolated reference")
        return 4
    if failed:
        print("Window differs from isolated reference")
        return 1
    if inconclusive:
        print("Inconclusive: default drift absent in at least one format")
        return 3
    print("Window matches isolated reference in both formats")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(render(*json.load(sys.stdin))))
    else:
        sys.exit(main())
