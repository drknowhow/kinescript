"""Verify the order audit compares by absolute frame index, including split boundaries."""
import pytest

from bench import frame_order


@pytest.mark.parametrize("fmt", ["rgba", "i420"])
def test_chunk_drift_and_shuffle(monkeypatch, fmt):
    calls = []

    def worker(scene, indices, layout, isolate):
        assert scene == "example" and layout == fmt and isolate
        calls.append(indices)
        hashes = {str(n): str(n) for n in indices}
        if len(calls) == 3:
            hashes["15"] = "changed in shuffle"
        if len(calls) == 5:
            hashes[str(indices[0])] = "changed at boundary"
        return hashes

    monkeypatch.setattr(frame_order, "process", worker)
    result = frame_order.audit("example", 11, 20, fmt, True)
    assert result == {"repeat": [], "shuffle": [15], "chunks": [15]}
    assert calls[0] == calls[1] == sorted(calls[2]) == calls[3] + calls[4] == list(range(11, 20))
    assert calls[0] != calls[2]
