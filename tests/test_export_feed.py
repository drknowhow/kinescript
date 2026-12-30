"""How frames reach the encoder: written from a thread while the next one draws, segments joined in order, and no
ffmpeg that reads the caller's stdin."""
import importlib
import subprocess
from pathlib import Path

import numpy as np
import pytest

import kinescript as k
from kinescript import media, output
from kinescript.render import Renderer


def scene(n=40, **canvas):
    return {"canvas": dict({"w": 320, "h": 180, "fps": 30, "duration": n / 30, "bg": "#102030"}, **canvas),
            "layers": [{"id": "r", "type": "rect", "x": [[0, 20], [n / 30, 300, "linear"]], "y": 90, "w": 40, "h": 40,
                        "fill": "#ff8000"}]}


def test_kept_buffers_hold_their_frame_until_that_many_more_are_asked_for():
    r = Renderer(k.Scene(scene()), even=True, alpha=False)
    if not r.yuv:
        pytest.skip("no GPU")
    want = [r.frame_i420(n).copy() for n in range(12)]
    held = []
    for n, px in enumerate(r.frames_i420(range(12), keep=3)):
        held = [*held[-3:], (n, px)]
        assert all(np.array_equal(a, want[m]) for m, a in held)


class Pipe:
    def __init__(self, fail_at=None):
        self.got, self.fail_at = [], fail_at

    def write(self, data):
        if len(self.got) == self.fail_at:
            raise BrokenPipeError
        self.got.append(bytes(data))


def test_the_feed_writes_every_frame_in_order():
    pipe = Pipe()
    feed = output._Feed(pipe)
    assert all(feed.put(np.full(8, n, np.uint8)) for n in range(20))
    feed.close()
    assert pipe.got == [bytes([n] * 8) for n in range(20)]


def test_the_feed_never_hangs_when_the_encoder_quits():
    pipe = Pipe(fail_at=2)
    feed = output._Feed(pipe)
    assert not all(feed.put(np.zeros(8, np.uint8)) for _ in range(50))
    feed.close()
    assert len(pipe.got) == 2


def test_an_encoder_that_cannot_start_reports_why(tmp_path, monkeypatch):
    monkeypatch.setattr(output, "_video_args", lambda *a, **kw: ["-c:v", "no_such_encoder"])
    with pytest.raises(RuntimeError, match="no_such_encoder"):
        k.render(scene(), str(tmp_path / "a.mp4"), workers=1)


def _frames(path, n):
    raw = subprocess.run([media.FFMPEG, "-v", "error", "-i", str(path), "-f", "rawvideo", "-"], capture_output=True,
                         stdin=subprocess.DEVNULL).stdout
    return np.frombuffer(raw, np.uint8).reshape(n, -1).astype(int)


def test_a_render_split_over_workers_has_every_frame_in_order(tmp_path):
    res = k.render(scene(60), str(tmp_path / "many.mp4"), workers=3)
    assert res["workers"] == 3 and res["frames"] == 60
    r = Renderer(k.Scene(scene(60)), even=True, alpha=False)
    if not r.yuv:
        pytest.skip("no GPU")
    want = np.stack([r.frame_i420(n).copy() for n in range(60)]).astype(int)
    got = _frames(tmp_path / "many.mp4", 60)
    # Nearer to its own frame than to the ones beside it, all the way through: none lost, doubled or out of place.
    err = np.array([[np.abs(got[n] - want[m]).mean() for m in range(60)] for n in range(60)])
    assert (err.argmin(axis=1) == np.arange(60)).all()


def test_no_ffmpeg_reads_the_callers_stdin(tmp_path, monkeypatch):
    """Under `kine mcp`, a decoder took bytes out of the requests waiting on stdin: they came back as parse errors."""
    clip, tone = str(tmp_path / "c.mp4"), str(tmp_path / "t.wav")
    for src, out in (("testsrc=s=320x180:r=30:d=2", clip), ("sine=d=2", tone)):
        subprocess.run([media.FFMPEG, "-v", "error", "-f", "lavfi", "-i", src, out], check=True,
                       stdin=subprocess.DEVNULL)
    spec = scene(60)
    spec["layers"].insert(0, {"id": "v", "type": "video", "src": clip, "x": 160, "y": 90, "w": 320, "h": 180})
    spec["audio"] = [{"src": tone, "role": "music"}]
    started, init = [], subprocess.Popen.__init__

    def record(self, args, *a, **kw):
        started.append((Path(args[0]).stem, kw.get("stdin")))
        init(self, args, *a, **kw)
    monkeypatch.setattr(subprocess.Popen, "__init__", record)
    k.render(spec, str(tmp_path / "o.mp4"), workers=1)
    assert {"ffmpeg", "ffprobe"} <= {name for name, _ in started}
    assert all(stdin is not None for _, stdin in started), started


def test_footage_plays_when_the_system_refuses_a_bigger_pipe(tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    clip = str(tmp_path / "c.mp4")
    subprocess.run([media.FFMPEG, "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:r=30:d=1", clip], check=True,
                   stdin=subprocess.DEVNULL)

    def refuse(*a):
        raise PermissionError("over the limit")
    monkeypatch.setattr(fcntl, "fcntl", refuse)
    proc, out = media._popen_reading([media.FFMPEG, "-v", "error", "-i", clip, "-f", "rawvideo", "-pix_fmt", "gray",
                                      "-"], 320 * 180)
    with proc, out:
        assert len(out.read()) == 30 * 320 * 180


def test_a_one_off_render_starts_fewer_processes(monkeypatch):
    s = k.Scene(scene(40, w=1920, h=1080))
    monkeypatch.setattr(importlib.import_module("kinescript.render"), "gpu_context", lambda: object())
    monkeypatch.setattr(output, "WARM", 120)  # kine mcp keeps its processes
    assert [output._workers(s, n, 20) for n in (200, 1038, 6000)] == [1, 4, 4]
    monkeypatch.setattr(output, "WARM", 0)
    assert [output._workers(s, n, 20) for n in (200, 1038, 2076, 6000)] == [1, 1, 2, 4]
