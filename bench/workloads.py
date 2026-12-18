"""Targets for bench.paired, executed in its isolated worker processes.

    python -m bench.paired bench.workloads:current bench.workloads:current -o noise.json -- check counters

Set KINE_BASE_TREE to an existing clean checkout and use bench.workloads:baseline
as the first target to compare revisions. Both read fixtures from the current
working directory. Start a new benchmark after changing any inputs.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile


def baseline(*args):
    path = Path(os.environ["KINE_BASE_TREE"]).resolve(strict=True)
    if not (path / "kinescript" / "__init__.py").is_file():
        raise ValueError("KINE_BASE_TREE must contain the baseline package")
    if sys.path[0] != str(path):
        sys.path.insert(0, str(path))
    return _run(path, *args)


def current(*args):
    return _run(Path.cwd(), *args)


def _run(root, operation, scene, workers=None):
    import kinescript as k
    from kinescript import output, verify

    if Path(k.__file__).resolve().parent != (root / "kinescript").resolve():
        raise RuntimeError("unexpected kinescript import")
    if scene == "counters":
        from bench.stress import counters
        src = k.Scene(counters())
    else:
        src = scene
    if operation == "check":
        result = verify.check(src)
        if not result["ok"]:
            raise RuntimeError(result["issues"][:3])
        raw = json.dumps(result, sort_keys=True).encode()
        return {"diagnostics_sha256": hashlib.sha256(raw).hexdigest()}
    if operation == "preview":
        # Include scene loading, renderer setup, drawing and readback of every frame.
        from kinescript.render import Renderer
        loaded = k.load(src)
        try:
            renderer = Renderer(loaded, scale=480 / loaded.w)
            for n in range(loaded.frames):
                renderer.frame(n)
            return {"frames": loaded.frames, "backend": renderer.backend}
        finally:
            loaded.close()
    if operation != "export":
        raise ValueError("choose check, preview or export")
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder) / "video.mp4"
        result = output.render(src, str(dest), quality="high", workers=int(workers) if workers else None)
        return {"bytes": dest.stat().st_size, **{key: result[key] for key in ("frames", "workers", "audio")}}
