"""Check whether GPU frames depend on render order or worker history.

Run from the repository root with python -m bench.frame_order marketing/promo.json.
--isolate is a diagnostic control, deliberately unsuitable for timing exports.
"""
import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path


def draw(scene, indices, fmt, isolate):
    import kinescript as k
    from kinescript.render import Renderer

    s = k.load(scene)
    try:
        r = Renderer(s, backend="gpu", even=True, alpha=False)
        if not indices or min(indices) < 0 or max(indices) >= s.frames:
            raise ValueError("empty or invalid frame range")

        def numbers():
            for n in indices:
                if isolate:
                    assert r.gr is not None  # backend="gpu" requires a context
                    if fmt == "i420":
                        # frames_i420 queues one readback ahead of the consumer.
                        import skia
                        r.gr.submit(skia.GrSyncCpu.kYes)
                        r.gr.checkAsyncWorkCompletion()
                    r.gr.freeGpuResources()
                yield n

        stream = r.frames_i420(numbers()) if fmt == "i420" else (r.frame(n) for n in numbers())
        return {str(n): hashlib.sha256(buf).hexdigest() for n, buf in zip(indices, stream, strict=True)}
    finally:
        s.close()


def process(scene, indices, fmt, isolate):
    cmd = [sys.executable, "-m", "bench.frame_order", "--worker"]
    payload = json.dumps([scene, indices, fmt, isolate])
    result = subprocess.run(cmd, input=payload, text=True, stdout=subprocess.PIPE, check=True)
    return json.loads(result.stdout)


def audit(scene, first, end, fmt, isolate):
    order = list(range(first, end))
    shuffled = order.copy()
    random.Random(17).shuffle(shuffled)
    ref = process(scene, order, fmt, isolate)
    middle = len(order) // 2
    comparisons = {
        "repeat": process(scene, order, fmt, isolate),
        "shuffle": process(scene, shuffled, fmt, isolate),
        "chunks": {**process(scene, order[:middle], fmt, isolate),
                   **process(scene, order[middle:], fmt, isolate)},
    }
    return {name: [n for n in order if data[str(n)] != ref[str(n)]]
            for name, data in comparisons.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--end", type=int, help="exclusive end frame")
    parser.add_argument("--isolate", action="store_true")
    parser.add_argument("-o", type=Path, help="archive mismatching frame numbers")
    args = parser.parse_args()
    import kinescript as k
    scene = k.load(args.scene)
    frames = scene.frames
    scene.close()
    end = frames if args.end is None else args.end
    if not 0 <= args.first < end - 1 < frames:
        parser.error("select at least two in-range frames")
    report = {"command": ["python", "-m", "bench.frame_order", *sys.argv[1:]], "frames": end - args.first}
    passed = True
    for fmt in ("rgba", "i420"):
        diffs = audit(args.scene, args.first, end, fmt, args.isolate)
        report[fmt] = diffs
        passed &= not any(diffs.values())
        print(fmt, {name: len(ns) for name, ns in diffs.items()}, flush=True)
    if args.o:
        with args.o.open("x", encoding="utf-8") as out:
            json.dump(report, out, indent=2)
    return 0 if passed else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(draw(*json.load(sys.stdin))))
    else:
        sys.exit(main())
