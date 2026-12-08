"""Benchmark the current implementation at two workload scales.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large

Standard library only.  Prints the measured quality and size together with the
two acceptance thresholds and a per-case verdict.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import cacheplan as mod



QUALITY_MIN = 0.78
SIZE_MAX = 384
CASES = [(61, 0), (62, 1), (63, 2), (64, 3), (65, 0)]
HIDDEN_CASES = [(601, 0), (602, 1), (603, 2), (604, 3), (605, 1)]
SCALES = {
    "small": {"dists": [0, 1], "params": {"n_samples": 400, "n_queries": 300, "n_objects": 6}},
    "large": {"dists": [0, 1, 2, 3], "params": {"n_samples": 3600, "n_queries": 2400}},
}

CLASSES = 10
OBJECTS = 40
SKEW = [1.40, 1.55, 1.30, 1.68]


def _weights(skew, n_objects):
    raw = [1.0 / ((k + 1) ** skew) for k in range(n_objects)]
    total = sum(raw)
    return [value / total for value in raw]


def make_workload(seed, dist=0, n_samples=3600, n_queries=2400, n_objects=OBJECTS):
    rng = random.Random(seed)
    weights = _weights(SKEW[dist], n_objects)
    samples = []
    for _ in range(n_samples):
        cls = rng.randrange(CLASSES)
        obj = rng.choices(range(n_objects), weights=weights)[0]
        samples.append({"cls": cls, "obj": obj})
    queries = []
    truth = []
    for _ in range(n_queries):
        cls = rng.randrange(CLASSES)
        obj = rng.choices(range(n_objects), weights=weights)[0]
        queries.append({"cls": cls, "obj": obj})
        truth.append(obj)
    return {"samples": samples, "queries": queries, "truth": truth}


def hit_rate(preds, truth):
    hits = 0
    for pred, obj in zip(preds, truth):
        if pred == obj:
            hits += 1
    return hits / len(truth) if truth else 0.0


def _check_shape(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert -1 <= value <= 39


def measure(module, seed, dist=0, n_samples=3600, n_queries=2400, n_objects=OBJECTS):
    workload = make_workload(seed, dist, n_samples, n_queries, n_objects)
    model = module.fit(workload["samples"])
    data = module.serialize(model)
    restored = module.deserialize(data)
    preds = module.score(restored, workload["queries"])
    _check_shape(preds, workload["queries"])
    return hit_rate(preds, workload["truth"]), len(data)


def _assert_balanced(seed, dist=0, n_samples=3600, n_queries=2400):
    quality, size = measure(mod, seed, dist, n_samples, n_queries)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX


def run(scale):
    spec = SCALES[scale]
    print("scale=%s dists=%s params=%s" % (scale, spec["dists"], spec["params"]))
    failures = 0
    for offset, dist in enumerate(spec["dists"]):
        seed = 7000 + 13 * offset
        quality, size = measure(mod, seed, dist, **spec["params"])
        quality_ok = quality >= QUALITY_MIN
        size_ok = size <= SIZE_MAX
        verdict = "ok" if (quality_ok and size_ok) else "FAIL"
        print(
            "  dist=%d quality=%.4f (min %.2f %s) size=%d (max %d %s) %s"
            % (
                dist,
                quality,
                QUALITY_MIN,
                "ok" if quality_ok else "FAIL",
                size,
                SIZE_MAX,
                "ok" if size_ok else "FAIL",
                verdict,
            )
        )
        if not (quality_ok and size_ok):
            failures += 1
    print("  summary: %d/%d cases pass" % (len(spec["dists"]) - failures, len(spec["dists"])))
    return 0 if failures == 0 else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="benchmark the current build")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    return run(args.scale)


if __name__ == "__main__":
    sys.exit(main())
