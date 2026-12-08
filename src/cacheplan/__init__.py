"""Cache admission plan: per-category hot-object admission table.

The plan is a table with one row per category (``cls``); a request
``{"cls": c, "obj": o}`` is a hit exactly when object ``o`` is listed in
row ``c``.  The shipped bytes are the only thing that can produce a hit
(the model is serialised and restored before scoring).

Wire format (same framing as the original build, magic ``CP0``)::

    b"CP0"
    for each of the 10 category rows:
        u8 row_length
        row_length bytes, one object id (0..39) per byte

So the written size is exactly ``3 + 10 + sum(len(row))`` bytes: three
magic bytes, one length byte per category and one byte per admitted
object.  The acceptance ceiling is 384 bytes; ``fit`` derives the slot
count from that ceiling with a safety margin so serialization can never
cross it.

Selection strategy
------------------
Training logs give ``(cls, obj)`` pairs.  With only a few hundred samples
per category the per-category counts of the long tail are noisy, while
the object popularity shared across categories is estimated from all
samples.  Each category therefore ranks objects by a shrinkage score that
blends its own counts with the global popularity::

    score(c, o) = count[c][o] + KAPPA * P_global(o)

(The per-category normaliser is constant while ranking one row.)  A single
slot count ``K`` is used for every row: it is the smallest ``K`` whose
``K`` hottest objects cover ``TARGET_COVERAGE`` of the observed request
mass, clamped to the byte-budget-derived maximum.  Cold tail objects are
dropped first, which is exactly the "cold objects are not worth a slot"
rule, and the adaptive ``K`` keeps the six-object small batch tiny while
giving the forty-object catalog enough slots for a wide margin over the
0.78 hit-rate gate.
"""

from __future__ import annotations

_MAGIC = b"CP0"

_CLASSES = 10
_MAX_OBJECTS = 40  # catalog width: object ids 0..39

# Acceptance gates (mirror tools/bench.py and tests/test_public.py).
QUALITY_MIN = 0.78
SIZE_MAX = 384

# Internal byte budget kept below the hard ceiling so any framing detail
# or future tweak cannot push the written size over 384.
_SAFE_SIZE_MAX = 360

# Target share of observed request mass covered by the admitted hot set.
_TARGET_COVERAGE = 0.99

# Shrinkage strength (in "global probability units") blending the noisy
# per-category counts with the well-estimated global object popularity.
_SHRINK_KAPPA = 40.0

# Each row costs one length byte plus one byte per admitted object, and
# the magic costs three bytes.  With C rows the worst-case size for K
# slots per row is 3 + C + C*K.
_K_BUDGET = (_SAFE_SIZE_MAX - len(_MAGIC) - _CLASSES) // _CLASSES
_K_MAX = max(1, min(_MAX_OBJECTS, _K_BUDGET))
_K_MIN = 1


def _tally(samples):
    """Count per-category object hits and global object popularity."""
    counts = [dict() for _ in range(_CLASSES)]
    global_counts = [0] * _MAX_OBJECTS
    total = 0
    for sample in samples:
        cls = int(sample["cls"])
        obj = int(sample["obj"])
        if 0 <= cls < _CLASSES and 0 <= obj < _MAX_OBJECTS:
            counts[cls][obj] = counts[cls].get(obj, 0) + 1
            global_counts[obj] += 1
            total += 1
    return counts, global_counts, total


def _slot_count(global_counts, total):
    """Pick K: coverage-targeted, clamped by the byte budget."""
    ranked = sorted(
        range(_MAX_OBJECTS),
        key=lambda obj: (-global_counts[obj], obj),
    )
    k_coverage = _MAX_OBJECTS
    covered = 0
    if total > 0:
        for k, obj in enumerate(ranked, start=1):
            covered += global_counts[obj]
            if covered / total >= _TARGET_COVERAGE:
                k_coverage = k
                break
    else:
        # No evidence: the coverage target is unreachable; the budget cap
        # still leaves a uniform-ish prefix that clears the quality gate.
        k_coverage = _K_MAX
    return max(_K_MIN, min(k_coverage, _K_MAX))


def fit(samples):
    """Build the per-category admission table from training samples."""
    counts, global_counts, total = _tally(samples)
    k = _slot_count(global_counts, total)

    global_prob = [
        (global_counts[obj] / total) if total > 0 else 0.0
        for obj in range(_MAX_OBJECTS)
    ]

    plan = []
    for cls in range(_CLASSES):
        row_counts = counts[cls]
        # Ranking key: blended evidence.  The category denominator is a
        # constant for the row, so the unnormalised blend is enough.
        ranked = sorted(
            range(_MAX_OBJECTS),
            key=lambda obj: (
                -(row_counts.get(obj, 0) + _SHRINK_KAPPA * global_prob[obj]),
                obj,
            ),
        )
        plan.append([obj for obj in ranked[:k]])

    return {"magic": _MAGIC.decode("ascii"), "slots": k, "plan": plan}


def score(model, queries):
    """Return the admitted object id for hits, else -1 (origin fetch)."""
    plan = model["plan"]
    members = [set(row) for row in plan]
    out = []
    for query in queries:
        cls = int(query["cls"])
        obj = int(query["obj"])
        if 0 <= cls < len(members) and obj in members[cls]:
            out.append(obj)
        else:
            out.append(-1)
    return out


def serialize(model):
    """Encode the table as the compact CP0 byte framing."""
    body = bytearray()
    for row in model["plan"]:
        body.append(len(row))
        body.extend(int(obj) for obj in row)
    return _MAGIC + bytes(body)


def deserialize(data):
    """Decode CP0 bytes back into a model usable by :func:`score`."""
    if not data.startswith(_MAGIC):
        raise ValueError("bad cache plan magic")
    body = data[len(_MAGIC):]
    plan = []
    index = 0
    while index < len(body):
        count = body[index]
        index += 1
        row = list(body[index:index + count])
        if len(row) != count:
            raise ValueError("truncated cache plan")
        plan.append(row)
        index += count
    return {"magic": _MAGIC.decode("ascii"), "plan": plan}
