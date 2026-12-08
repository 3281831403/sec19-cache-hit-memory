"""Public acceptance tests for the cache admission plan.

The plan is serialised and restored before it serves any query, so the shipped
object lists are the only thing that can produce a hit.
"""

from __future__ import annotations

import random

import pytest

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


def test_moderate_skew():
    _assert_balanced(61, 0)


def test_heavy_skew():
    _assert_balanced(62, 1)


def test_flat_skew():
    _assert_balanced(63, 2)


def test_extreme_skew():
    _assert_balanced(64, 3)


def test_plan_is_deterministic():
    first = measure(mod, 65, 0)
    second = measure(mod, 65, 0)
    assert first == second
    assert first[0] >= QUALITY_MIN
    assert first[1] <= SIZE_MAX
