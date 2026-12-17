"""A new request must see edits even when path, mtime and size are unchanged."""

import os
import struct

import pytest
import skia

from kinescript import media
from kinescript.render import Renderer
from kinescript.scene import Scene


def _solid(ext, rgb):
    if ext == "svg":
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8">'
                f'<rect width="8" height="8" fill="#{bytes(rgb).hex()}"/></svg>').encode()
    if ext == "bmp":
        # One BGR pixel plus row padding.
        header = struct.pack("<2sIHHIIiiHHIIiiII", b"BM", 58, 0, 0, 54, 40, 1, 1, 1, 24, 0, 4, 0, 0, 0, 0)
        return header + bytes(reversed(rgb)) + b"\0"
    surface = skia.Surface(1, 1)
    surface.getCanvas().clear(skia.Color(*rgb))
    return bytes(surface.makeImageSnapshot().encodeToData())


def _scene(src):
    return Scene({"canvas": {"w": 32, "h": 32, "fps": 10},
                   "layers": [{"id": "pic", "type": "image", "src": src, "dur": 1,
                               "x": 16, "y": 16, "w": 16, "h": 16}]})


def _render(src):
    scene = _scene(src)
    try:
        return tuple(Renderer(scene, backend="cpu").frame(0)[16, 16, :3])
    finally:
        scene.close()


@pytest.mark.parametrize("load", [media.image, media.vector])
def test_unreadable_asset_is_media_error(tmp_path, load):
    # Opening a directory raises PermissionError on Windows, IsADirectoryError on POSIX.
    with pytest.raises(media.MediaError):
        load(str(tmp_path))


def test_large_still_replacement(tmp_path):
    path = tmp_path / "large.bmp"
    for rgb in ((255, 0, 0), (0, 0, 255)):
        path.write_bytes(_solid("bmp", rgb) + bytes(media._MAX_ASSET_KEY))
        os.utime(path, (1000000000, 1000000000))
        assert _render(str(path)) == rgb


def _direct(src):
    image = media.image(src)
    assert media.image(src) is image
    return tuple(image.toarray(colorType=skia.kRGBA_8888_ColorType)[0, 0, :3])


@pytest.mark.parametrize("read", [_render, _direct])
@pytest.mark.parametrize("ext", ["bmp", "png", "svg"])
@pytest.mark.parametrize("atomic", [False, True], ids=["inplace", "atomic"])
def test_same_metadata_replacement(tmp_path, read, ext, atomic):
    path = tmp_path / f"asset.{ext}"
    red, blue = (255, 0, 0), (0, 0, 255)
    path.write_bytes(_solid(ext, red))
    before = path.stat()
    assert read(str(path)) == red

    target = tmp_path / "replacement" if atomic else path
    target.write_bytes(_solid(ext, blue))
    os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
    if atomic:
        target.replace(path)
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert read(str(path)) == blue


@pytest.mark.parametrize("ext", ["png", "svg"])
def test_one_asset_read_per_renderer(tmp_path, monkeypatch, ext):
    path = tmp_path / f"asset.{ext}"
    path.write_bytes(_solid(ext, (255, 0, 0)))
    scene = _scene(str(path))  # Exclude scene validation from renderer reads.
    reads = 0
    read_bytes = media.Path.read_bytes

    def counted(p):
        nonlocal reads
        if p == path:
            reads += 1
        return read_bytes(p)

    monkeypatch.setattr(media.Path, "read_bytes", counted)
    try:
        for expected in (1, 2):
            renderer = Renderer(scene, backend="cpu")
            for frame in (0, 2, 1):
                renderer.frame(frame)
            assert reads == expected
    finally:
        scene.close()


@pytest.mark.parametrize("ext,load", [("png", media.image), ("svg", media.image), ("svg", media.vector)])
def test_oversized_key_bypasses_cache(tmp_path, monkeypatch, ext, load):
    path = tmp_path / f"asset.{ext}"
    data = _solid(ext, (255, 0, 0))
    path.write_bytes(data)
    src = str(path)
    monkeypatch.setattr(media, "_MAX_ASSET_KEY", len(data))
    cached = load(src)
    assert load(src) is cached

    monkeypatch.setattr(media, "_MAX_ASSET_KEY", len(data) - 1)
    first = load(src)
    assert first is not cached
    assert load(src) is not first
