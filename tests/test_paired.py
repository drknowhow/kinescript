import json
import os

import pytest

from bench import paired


def samples(a, b):
    return [{"baseline": {"ms": x}, "candidate": {"ms": y}} for x, y in zip(a, b)]


def test_paired_savings_and_tail():
    pairs = samples([10, 10, 10, 20, 30], [9, 8, 7, 17, 27])
    result = paired.summarize(pairs)
    assert result == paired.summarize(pairs)
    assert result["baseline"] == {"median_ms": 10, "p95_ms": 30}
    assert result["candidate"] == {"median_ms": 9, "p95_ms": 27}
    assert result["median_savings_ms"] == 3
    assert result["median_paired_speedup"] == pytest.approx(20 / 17)
    assert result["savings_ci95_ms"] == [1, 3]
    assert result["timing"] == "faster"
    assert paired.summarize(samples([1] * 100, range(1, 101)))["candidate"]["p95_ms"] == 95


@pytest.mark.parametrize("candidate, expected", [
    (97, "hold"), (103, "hold"), (95, "faster"), (105, "slower"),
])
def test_five_percent_floor(candidate, expected):
    result = paired.summarize(samples([100] * 5, [candidate] * 5))
    assert result["timing"] == expected


def test_noise_and_confidence_are_independent_gates():
    result = paired.summarize(samples(range(8, 13), range(6, 11)))
    assert result["baseline_mad_ms"] == 1
    assert result["savings_ci95_ms"] == [2, 2]
    assert result["timing"] == "hold"  # exactly twice MAD
    uncertain = paired.summarize(samples([10] * 5, [5, 5, 5, 10, 10]))
    assert uncertain["savings_ci95_ms"][0] == 0
    assert uncertain["timing"] == "hold"
    assert paired.summarize(samples([1] * 5, [2] * 5))["timing"] == "slower"


@pytest.mark.parametrize("values", [[1] * 4, [1] * 4 + [float("nan")], [0] * 5])
def test_invalid_samples(values):
    with pytest.raises(ValueError):
        paired.summarize(samples(values, values))


def test_archive_and_worker_lifetime(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + os.pathsep + os.getenv("PYTHONPATH", ""))
    (tmp_path / "synthetic_trial.py").write_text("""
calls = 0

def run(arm, arg):
    global calls
    calls += 1
    print("workload log")
    return [calls, arm, arg, sum(range(1000))]

def old(arg):
    return run("baseline", arg)

def new(arg):
    return run("candidate", arg)
""")
    path = tmp_path / "results.json"
    argv = ["synthetic_trial:old", "synthetic_trial:new", "-o", str(path),
            "--metadata", '{"power":"AC"}', "--", "--example"]
    paired.main(argv)
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["command"][3:] == argv
    assert report["metadata"]["power"] == "AC"
    for mode, calls in [("cold", 1), ("warm", 2)]:
        section = report[mode]
        assert section["summary"]["pairs"] == len(section["raw"]) == 5
        for i, pair in enumerate(section["raw"]):
            assert pair["order"] == ["baseline", "candidate"][::(-1) ** i]
            for arm in pair["order"]:
                assert pair[arm]["ms"] > 0
                assert pair[arm]["metrics"] == [calls, arm, "--example", 499500]
    with pytest.raises(SystemExit):
        paired.main(argv)
    assert json.loads(path.read_text(encoding="utf-8")) == report
