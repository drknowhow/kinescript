"""CPU fidelity gates. Run python bench/fidelity.py raw|export -h.

Raw inputs are tightly packed RGBA8 streams. Export requires a lossless
source video and two encodes in planar YUV or YUVA (including I420 Y4M
and ProRes 4444). Convert RGB beforehand with explicit matrix and range.
Alpha must be visible to the default decoder. WebM requiring a libvpx
override is unsupported. Requires ffmpeg and ffprobe on PATH.
Exit 0 for pass, 1 for regression, 2 for invalid input/tool failure.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import re
import subprocess

import numpy as np


def raw(reference, candidate, width, height):
    """Compare every byte, including RGB under zero alpha."""
    if min(width, height) <= 0:
        raise ValueError("invalid dimensions")
    stride = width * height * 4
    counts = np.zeros(4, dtype=np.int64)
    first = None
    frames = 0
    with open(reference, "rb") as left, open(candidate, "rb") as right:
        while True:
            a, b = left.read(stride), right.read(stride)
            if not a and not b:
                break
            if len(a) != stride or len(b) != stride:
                raise ValueError(f"incomplete or missing frame {frames}")
            if a != b:
                diff = np.frombuffer(a, np.uint8) != np.frombuffer(b, np.uint8)
                counts += diff.reshape(-1, 4).sum(axis=0)
                if first is None:
                    pixel, channel = divmod(int(diff.argmax()), 4)
                    first = dict(frame=frames, x=pixel % width, y=pixel // width,
                                 channel="RGBA"[channel])
            frames += 1
    if not frames:
        raise ValueError("empty stream")
    return dict(frames=frames, differences=dict(zip("RGBA", counts.tolist())),
                first=first, failures=[c for c, n in zip("RGBA", counts) if n])


def run(*args):
    result = subprocess.run(args, capture_output=True, text=True, errors="replace")
    if result.returncode:
        raise ValueError(f"{args[0]} failed: {result.stderr.strip()}")
    return result.stdout


TAGS = ("color_range", "color_space", "color_transfer", "color_primaries",
        "chroma_location")


def probe(path) -> dict:
    def entries(*args):
        return json.loads(run("ffprobe", "-v", "error", "-of", "json", *args, path))

    streams = entries("-show_streams")["streams"]
    video = next(s for s in streams if s["codec_type"] == "video")
    fmt = video["pix_fmt"]
    if not fmt.startswith("yuv"):
        raise ValueError(f"unsupported pixel format {fmt}: convert to YUV with explicit matrix and range: {path}")
    # Native VP9 can report yuv420p even when WebM carries a separate alpha plane.
    if not fmt.startswith("yuva") and any(
        key.lower() == "alpha_mode" and str(value).strip() != "0"
        for key, value in video.get("tags", {}).items()
    ):
        raise ValueError(f"hidden alpha_mode requires an alpha-capable decoder: {path}")
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    ticks = Fraction(video["time_base"])
    frames = entries("-select_streams", "v:0", "-show_entries", "frame=pts")["frames"]
    pts = [f["pts"] * ticks for f in frames]
    if not pts or any(a >= b for a, b in zip(pts, pts[1:])):
        raise ValueError(f"empty or unordered video: {path}")
    offset = None
    if audio:
        offset = audio["start_pts"] * Fraction(audio["time_base"]) - pts[0]
    return dict(size=(video["width"], video["height"]), pts=pts, offset=offset,
                duration=video.get("duration_ts", 0) * ticks,
                fps=Fraction(video["avg_frame_rate"]), pix_fmt=video["pix_fmt"],
                **{key: video.get(key) for key in TAGS})


def quality(scores):
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("invalid SSIM")
    return dict(mean=float(np.mean(scores)), p05=float(np.percentile(scores, 5)),
                worst=float(min(scores)), worst_frame=int(np.argmin(scores)))


def ssim(source, path, fmt, count):
    # Pair by index. Timing is checked separately, without rounding to seconds.
    # Compare YUV samples. An untagged Y4M paired with tagged BT.709 can
    # otherwise trigger an automatic matrix conversion even for identical I420.
    filters = f"setparams=colorspace=unknown:range=unknown,format={fmt},settb=1/1,setpts=N"
    graph = (f"[0:v:0]{filters}[src];"
             f"[1:v:0]{filters}[out];"
             "[src][out]ssim=stats_file=-:shortest=1")
    stats = run("ffmpeg", "-v", "error", "-xerror", "-i", source, "-i", path,
                "-filter_complex", graph, "-an", "-f", "null", "-")
    scores = [float(x) for x in re.findall(r"All:(\S+)", stats)]
    if len(scores) != count:
        raise ValueError("incomplete SSIM output")
    return quality(scores)


def alpha(path, count):
    # Preserve >8-bit ProRes alpha. Extract before conversion so missing
    # alpha cannot silently become a synthetic opaque plane.
    output = run("ffmpeg", "-v", "error", "-xerror", "-i", path, "-map", "0:v:0",
                 "-noauto_conversion_filters", "-vf", "alphaextract", "-fps_mode", "passthrough",
                 "-f", "framehash", "-hash", "sha256", "-")
    hashes = [line.split(",")[-1].strip() for line in output.splitlines()
              if line and not line.startswith("#")]
    if len(hashes) != count:
        raise ValueError("incomplete alpha output")
    return hashes


def export(source, reference, candidate, check_alpha=False, limit_size=False):
    src, ref, new = map(probe, (source, reference, candidate))
    failures = []
    report: dict = dict(failures=failures)
    for name, path, info in (("reference", reference, ref), ("candidate", candidate, new)):
        report[name] = dict(frames=len(info["pts"]), bytes=Path(path).stat().st_size,
                            audio_offset=str(info["offset"]), pix_fmt=info["pix_fmt"],
                            **{k: info[k] for k in TAGS})
        if info["size"] != src["size"]:
            failures.append(name + ".dimensions")
        if len(info["pts"]) != len(src["pts"]):
            failures.append(name + ".frames")
    if failures:
        return report
    for key in (*TAGS, "pix_fmt", "fps", "duration", "pts"):
        if ref[key] != new[key]:
            failures.append(key)
    a, b = ref["offset"], new["offset"]
    if (a is None) != (b is None) or (a is not None and abs(a - b) > Fraction(1, 1000)):
        failures.append("audio_offset")
    if limit_size and report["candidate"]["bytes"] > report["reference"]["bytes"]:
        failures.append("bytes")
    count = len(src["pts"])
    for name, path in (("reference", reference), ("candidate", candidate)):
        report[name]["ssim"] = ssim(source, path, ref["pix_fmt"], count)
    for metric in ("mean", "p05", "worst"):
        if report["candidate"]["ssim"][metric] < report["reference"]["ssim"][metric]:
            failures.append("ssim." + metric)
    if check_alpha or ref["pix_fmt"].startswith("yuva"):
        left, right = alpha(reference, count), alpha(candidate, count)
        if left != right:
            failures.append("alpha")
            report["first_alpha_frame"] = next(i for i in range(count) if left[i] != right[i])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    pixels = modes.add_parser("raw", help="compare packed RGBA8 files")
    pixels.set_defaults(compare=raw)
    pixels.add_argument("width", type=int)
    pixels.add_argument("height", type=int)
    video = modes.add_parser("export", help="compare two encodes against one source")
    video.set_defaults(compare=export)
    video.add_argument("source")
    video.add_argument("--check-alpha", action="store_true", help="require decoded alpha")
    video.add_argument("--limit-size", action="store_true", help="reject larger files")
    for mode in (pixels, video):
        mode.add_argument("reference")
        mode.add_argument("candidate")
    args = vars(parser.parse_args())
    compare = args.pop("compare")
    try:
        report = compare(**args)
    except (OSError, ValueError, KeyError, StopIteration, ZeroDivisionError) as exc:
        parser.error(f"cannot compare inputs: {exc!r}")
    print(json.dumps(report, indent=2))
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
