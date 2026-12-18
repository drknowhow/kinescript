r"""Compare two Python callables on identical string arguments.

    python -m bench.paired trials:old trials:new -o run.json --pairs 10 \
        --metadata '{"power":"AC","clocks":"stock","temperatures":"unavailable"}' -- promo

Run from the project root. Each function completes one synchronous pass and may
return JSON metrics (e.g. peak_bytes, output_bytes). Keep profiling off. Supply
revision, dependency/driver versions and machine controls via --metadata.
Cold includes interpreter startup through exit. Warm times only the second call
in a fresh worker, so module globals can retain setup. No system caches cleared.
Use --pairs 100 for preview latency. Increase pairs for inconclusive results.
"""
import argparse
import importlib
import json
import math
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter_ns


BOOTSTRAP_SEED = 18
RESAMPLES = 10_000


def summarize(pairs):
    """Percentile bootstrap of paired median savings, in milliseconds."""
    n = len(pairs)
    if n < 5:
        raise ValueError("need at least five pairs")
    a, b = ([p[arm]["ms"] for p in pairs] for arm in ("baseline", "candidate"))
    if any(not math.isfinite(t) or t <= 0 for t in a + b):
        raise ValueError("expected positive finite timings")
    base = median(a)
    noise = median(abs(t - base) for t in a)
    savings = [x - y for x, y in zip(a, b)]
    gain = median(savings)
    rng = random.Random(BOOTSTRAP_SEED)
    draws = sorted(median(rng.choices(savings, k=n)) for _ in range(RESAMPLES))
    tail = RESAMPLES // 40  # 2.5% in each tail
    lo, hi = draws[tail - 1], draws[-tail - 1]
    verdict = "hold"
    if abs(gain) >= 0.05 * base and abs(gain) > 2 * noise:
        if gain > 0 and lo > 0:
            verdict = "faster"
        elif gain < 0 and hi < 0:
            verdict = "slower"

    def latency(values):
        return {"median_ms": median(values), "p95_ms": sorted(values)[math.ceil(.95 * n) - 1]}

    return {"pairs": n, "baseline": latency(a), "candidate": latency(b),
            "baseline_mad_ms": noise, "median_savings_ms": gain,
            "median_paired_speedup": median(x / y for x, y in zip(a, b)),
            "savings_ci95_ms": [lo, hi], "timing": verdict}


def _worker(mode, target, *args):
    module, name = target.split(":")
    run = getattr(importlib.import_module(module), name)
    if mode == "warm":
        run(*args)
    start = perf_counter_ns()
    metrics = run(*args)
    elapsed = perf_counter_ns() - start
    print("\n" + json.dumps({"ms": elapsed / 1e6, "metrics": metrics}, allow_nan=False))


def measure(mode, target, args):
    cmd = [sys.executable, "-m", "bench.paired", "--worker", mode, target, *args]
    start = perf_counter_ns()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, check=True)
    elapsed = perf_counter_ns() - start
    sample = json.loads(proc.stdout.splitlines()[-1])
    if mode == "cold":
        sample["ms"] = elapsed / 1e6
    return sample


def collect(mode, targets, args, count):
    pairs = []
    for i in range(count):
        order = ["baseline", "candidate"]
        if i % 2:
            order.reverse()
        pair = {"order": order}
        for arm in order:
            pair[arm] = measure(mode, targets[arm], args)
        pairs.append(pair)
    return {"raw": pairs, "summary": summarize(pairs)}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", help="module:function")
    parser.add_argument("candidate", help="module:function")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["cold", "warm", "both"], default="both")
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--metadata", type=json.loads, default={}, help="JSON object with run controls")
    split = argv.index("--") if "--" in argv else len(argv)
    opts = parser.parse_args(argv[:split])
    if opts.pairs < 5 or not isinstance(opts.metadata, dict):
        parser.error("need at least five pairs and a metadata object")
    targets = {"baseline": opts.baseline, "candidate": opts.candidate}
    controls = dict.fromkeys(("versions", "power", "clocks", "temperatures"), "unrecorded")
    controls.update(opts.metadata)
    report = {"command": [sys.executable, "-m", "bench.paired", *argv],
              "cwd": str(Path.cwd()), "started": datetime.now(timezone.utc).isoformat(),
              "python": sys.version, "platform": platform.platform(), "host": platform.node(),
              "metadata": controls, "targets": targets,
              "bootstrap": {"seed": BOOTSTRAP_SEED, "resamples": RESAMPLES}}
    modes = ("cold", "warm") if opts.mode == "both" else (opts.mode,)
    if opts.output.exists():
        parser.error("choose a new output path")
    for mode in modes:
        report[mode] = collect(mode, targets, argv[split + 1:], opts.pairs)
        print(mode, json.dumps(report[mode]["summary"]))
    with opts.output.open("x", encoding="utf-8") as archive:
        json.dump(report, archive, indent=2, allow_nan=False)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        _worker(*sys.argv[2:])
    else:
        main()
