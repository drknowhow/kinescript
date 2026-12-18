"""CPU-only tests for the GPU resource reset diagnostic."""
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import skia


def layer(kind, start, end, **raw):
    return SimpleNamespace(type=kind, raw=raw, t_in=start, t_out=end)


def scene(*layers):
    return SimpleNamespace(fps=8, all_layers=lambda: iter(layers))


def test_windows_keeps_each_large_literal_text_or_counter_in_scene_order():
    from bench.gpu_windows import windows

    s = scene(
        layer("counter", 1, 2, size=260),
        layer("rect", 0, 3, size=300),
        layer("text", 0.5, 1.5, size=160.25),
        layer("text", 1, 2, size=161),
    )
    assert windows(s) == ((1, 2), (0.5, 1.5), (1, 2))


@pytest.mark.parametrize("size", [160, 159.9, True, False, None, "=200+t", "260", [[0, 260]], {}])
def test_windows_ignores_missing_small_or_nonliteral_sizes(size):
    from bench.gpu_windows import windows

    assert windows(scene(layer("text", 0, 1), layer("counter", 0, 1, size=size))) == ()


@pytest.mark.parametrize("fmt", ["rgba", "i420"])
@pytest.mark.parametrize("mode", ["base", "all", "window"])
def test_indices_resets_before_each_matching_yield(mode, fmt):
    from bench.gpu_windows import indices

    s = scene(
        layer("text", 0.25, 0.75, size=200),
        layer("counter", 0.5, 1, size=260),
        layer("text", 1.25, 1.5, size=161),
    )
    gr = Mock(spec_set=["submit", "checkAsyncWorkCompletion", "freeGpuResources"])
    renderer = SimpleNamespace(s=s, gr=gr)
    frames = [8, 2, 1, 4, 7, 6, 10, 12, 4, 9, 11]
    stream = indices(renderer, iter(frames), mode, fmt)
    reset = [call.freeGpuResources()]
    if fmt == "i420":
        reset = [call.submit(skia.GrSyncCpu.kYes), call.checkAsyncWorkCompletion(), *reset]

    assert gr.mock_calls == []
    for n in frames:
        assert next(stream) == n
        # At 8 fps the overlapping intervals cover [2, 8), then [10, 12).
        active = 2 <= n < 8 or 10 <= n < 12
        expected = mode == "all" or (mode == "window" and active)
        assert gr.mock_calls == (reset if expected else [])
        gr.reset_mock()
    with pytest.raises(StopIteration):
        next(stream)
    assert gr.mock_calls == []


@pytest.mark.parametrize(("case", "exit_code"), [
    ("fixed", 0),
    ("missing_control", 3),
    ("unstable_reference", 4),
    ("chunk_mismatch", 1),
])
def test_audit_and_main_verdicts(monkeypatch, case, exit_code):
    from bench import gpu_windows as gpu

    s = scene()
    s.frames = 4
    s.close = Mock()
    monkeypatch.setattr(gpu, "load", lambda path: s)
    monkeypatch.setattr(gpu.sys, "argv", ["gpu_windows", "scene.json"])
    seen_reference = set()

    def process(path, mode, fmt, frames):
        hashes = {str(n): f"{fmt}-{n}" for n in frames}
        if mode == "all":
            if case == "unstable_reference" and fmt == "rgba" and fmt in seen_reference:
                hashes["1"] = "unstable"
            seen_reference.add(fmt)
        elif mode == "base":
            if not (case == "missing_control" and fmt == "rgba"):
                hashes["0"] = "drift"
        elif mode == "window":
            if case == "chunk_mismatch" and fmt == "i420" and frames == [2, 3]:
                hashes["3"] = "wrong"
        else:
            pytest.fail(f"unexpected mode {mode}")
        return hashes

    monkeypatch.setattr(gpu, "process", process)
    audit = gpu.audit
    results = {}

    def record_audit(path, count, fmt):
        results[fmt] = audit(path, count, fmt)
        return results[fmt]

    monkeypatch.setattr(gpu, "audit", record_audit)
    assert gpu.main() == exit_code
    s.close.assert_called_once_with()
    for fmt in ("rgba", "i420"):
        assert results[fmt] == {
            "reference_repeat": [1] if case == "unstable_reference" and fmt == "rgba" else [],
            "base": [] if case == "missing_control" and fmt == "rgba" else [0],
            "window": [],
            "repeat": [],
            "shuffle": [],
            "chunks": [3] if case == "chunk_mismatch" and fmt == "i420" else [],
        }


def test_render_rejects_cpu_fallback(monkeypatch):
    from bench import gpu_windows as gpu

    s = SimpleNamespace(frames=4, close=Mock())
    # Keep gr non-null so the backend check must reject the fallback on its own.
    renderer = Mock(backend="cpu", gr=Mock())
    monkeypatch.setattr(gpu, "load", lambda path: s)
    monkeypatch.setattr(gpu, "Renderer", Mock(return_value=renderer))
    with pytest.raises(RuntimeError, match="active GPU renderer"):
        gpu.render("scene.json", "base")
    renderer.frames_i420.assert_not_called()
    s.close.assert_called_once_with()
