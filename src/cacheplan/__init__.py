"""Cache admission plan (current build).

Each class admits its hottest objects, capped at a fixed number of slots.  The
cap keeps the plan small and is generous for toy catalogs, but it leaves a long
tail unserved once a class holds many objects.
"""

from __future__ import annotations

_MAGIC = b"CP0"
_SLOTS = 3
_CLASSES = 10


def fit(samples):
    counts = [dict() for _ in range(_CLASSES)]
    for s in samples:
        cls = int(s["cls"])
        obj = int(s["obj"])
        if 0 <= cls < _CLASSES:
            counts[cls][obj] = counts[cls].get(obj, 0) + 1
    plan = []
    for cls in range(_CLASSES):
        ranked = sorted(counts[cls].items(), key=lambda pair: (-pair[1], pair[0]))
        plan.append([obj for obj, _count in ranked[:_SLOTS]])
    return {"plan": plan}


def score(model, queries):
    plan = model["plan"]
    members = [set(rows) for rows in plan]
    out = []
    for q in queries:
        cls = int(q["cls"])
        obj = int(q["obj"])
        if 0 <= cls < len(members) and obj in members[cls]:
            out.append(obj)
        else:
            out.append(-1)
    return out


def serialize(model):
    body = bytearray()
    for rows in model["plan"]:
        body.append(len(rows))
        body.extend(rows)
    return _MAGIC + bytes(body)


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("bad cache plan")
    body = data[len(_MAGIC):]
    plan = []
    index = 0
    while index < len(body):
        count = body[index]
        index += 1
        rows = list(body[index:index + count])
        if len(rows) != count:
            raise ValueError("truncated cache plan")
        plan.append(rows)
        index += count
    return {"plan": plan}