"""Small CPU-only fixtures for the benchmark gates."""
from fractions import Fraction
import json
import shutil
import subprocess

import pytest

from bench import fidelity


@pytest.mark.parametrize("channel", [0, 1, 2, 3])
def test_one_byte_under_transparency(tmp_path, channel):
    a, b = tmp_path / "a", tmp_path / "b"
    data = bytearray(32)
    a.write_bytes(data)
    b.write_bytes(data)
    assert not fidelity.raw(a, b, 2, 2)["failures"]
    data[24 + channel] = 1
    b.write_bytes(data)
    result = fidelity.raw(a, b, 2, 2)
    assert result["failures"] == ["RGBA"[channel]]
    assert result["first"] == dict(frame=1, x=0, y=1, channel="RGBA"[channel])


@pytest.mark.parametrize("length", [0, 3, 4, 9])
def test_bad_length(tmp_path, length):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(bytes(8))
    b.write_bytes(bytes(length))
    with pytest.raises(ValueError):
        fidelity.raw(a, b, 1, 1)


def test_tail():
    scores = fidelity.quality([1.] * 20 + [.25, .75])
    assert scores["worst_frame"] == 20
    assert scores["worst"] == .25
    assert scores["p05"] == pytest.approx(.7625)
    assert scores["mean"] == pytest.approx(21 / 22)


@pytest.fixture
def clip(tmp_path):
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("ffmpeg and ffprobe required")

    def make(name, filters="null", *, prores=False, frames=4, matrix="bt709", audio_ms=None):
        path = tmp_path / (name + (".mov" if prores else ".mkv"))
        codec = (["-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le"]
                 if prores else ["-c:v", "ffv1", "-pix_fmt", "yuv420p"])
        audio = [] if audio_ms is None else [
            "-itsoffset", f"{audio_ms}ms", "-f", "lavfi", "-i",
            "anullsrc=r=48000:cl=mono:d=0.3", "-c:a", "pcm_s16le"]
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        "testsrc2=size=32x32:rate=10", *audio, "-vf", filters,
                        "-frames:v", str(frames), "-fps_mode", "passthrough",
                        "-colorspace", matrix, *codec, "-threads", "1", path], check=True)
        return path

    return make


def test_i420_y4m_source(clip, tmp_path):
    ref = clip("reference")
    source = tmp_path / "source.y4m"
    subprocess.run(["ffmpeg", "-v", "error", "-i", ref, "-pix_fmt", "yuv420p", source], check=True)
    report = fidelity.export(source, ref, ref)
    assert not report["failures"]
    assert report["candidate"]["ssim"]["mean"] == 1


def test_reject_implicit_rgb_conversion(clip, tmp_path):
    ref = clip("bt709")
    rgb = tmp_path / "rgb.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=32x32:rate=10",
                    "-frames:v", "4", "-c:v", "ffv1", "-pix_fmt", "bgr0", "-threads", "1", rgb], check=True)
    with pytest.raises(ValueError, match="matrix and range"):
        fidelity.export(rgb, ref, ref)


@pytest.mark.parametrize("tag", ["alpha_mode", "ALPHA_MODE"])
def test_reject_hidden_webm_alpha(monkeypatch, tag):
    # Reproduce native VP9 probe output without requiring a libvpx encoder.
    stream = dict(codec_type="video", codec_name="vp9", pix_fmt="yuv420p", tags={tag: "1"})
    monkeypatch.setattr(fidelity, "run", lambda *args: json.dumps({"streams": [stream]}))
    with pytest.raises(ValueError, match="hidden alpha_mode"):
        fidelity.probe("transparent.webm")


def test_same_source_and_regression(clip):
    source = clip("source")
    worse = clip("worse", "negate")
    report = fidelity.export(source, worse, source)
    assert not report["failures"]
    assert report["candidate"]["ssim"]["mean"] == 1
    assert report["reference"]["ssim"]["mean"] < 1
    report = fidelity.export(source, source, worse)
    assert report["failures"] == ["ssim.mean", "ssim.p05", "ssim.worst"]


def test_timing_tags_and_count(clip):
    source = clip("source")
    shifted = clip("shift", "setpts=PTS+1", matrix="smpte170m")
    failures = fidelity.export(source, source, shifted)["failures"]
    assert {"pts", "color_space"} <= set(failures)
    short = clip("short", frames=3)
    assert fidelity.export(source, source, short)["failures"] == ["candidate.frames"]


def test_audio_stream_start(clip):
    ref = clip("ref", audio_ms=0)
    late = clip("late", audio_ms=2)
    assert fidelity.probe(late)["offset"] == Fraction(2, 1000)
    assert "audio_offset" in fidelity.export(ref, ref, late)["failures"]


def test_require_alpha(clip):
    opaque = clip("opaque")
    with pytest.raises(ValueError, match="ffmpeg failed"):
        fidelity.export(opaque, opaque, opaque, check_alpha=True)


def test_prores_alpha(clip):
    def make(name, level):
        return clip(name, f"format=yuva444p10le,geq=lum='lum(X,Y)':a={level}", prores=True)
    a, b = make("a", 512), make("b", 513)
    assert not fidelity.export(a, a, a)["failures"]
    report = fidelity.export(a, a, b)
    assert "alpha" in report["failures"]
    assert report["first_alpha_frame"] == 0


@pytest.mark.parametrize("offset,failed", [(1, False), (-1, False), (2, True), (None, True)])
def test_audio_tolerance_and_size(monkeypatch, tmp_path, offset, failed):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"a")
    b.write_bytes(b"ab")

    def probe(path):
        start = 0 if path == a else offset
        return dict(size=(32, 32), pts=[0], duration=1, fps=1, pix_fmt="yuv420p",
                    offset=None if start is None else Fraction(start, 1000),
                    **dict.fromkeys(fidelity.TAGS))

    monkeypatch.setattr(fidelity, "probe", probe)
    monkeypatch.setattr(fidelity, "ssim", lambda *args: fidelity.quality([1.]))
    failures = fidelity.export(a, a, b, limit_size=True)["failures"]
    assert ("audio_offset" in failures) == failed
    assert "bytes" in failures
