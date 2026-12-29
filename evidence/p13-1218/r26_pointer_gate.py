#!/usr/bin/env python3
"""Pointer-plumbing equality gate and its no-exec planted bad case."""

import re
import sys

FIELDS = ("hits", "inserts", "lru_evictions", "resident_bytes")


def parse_engine_line(line):
    if not line.startswith("[qmm-dcache-stats]"):
        return None
    values = {}
    for field in FIELDS:
        match = re.search(r"\b" + field + r"=(-?\d+)", line)
        if match is None:
            return None
        values[field] = int(match.group(1))
    return values


def snapshot_as_engine(snapshot):
    return {
        "hits": int(snapshot["hits"]),
        "inserts": int(snapshot["inserts"]),
        "lru_evictions": int(snapshot["evictions"]),
        "resident_bytes": int(snapshot["resident_bytes"]),
    }


def matches(snapshot, engine_line):
    engine = parse_engine_line(engine_line)
    return engine is not None and snapshot_as_engine(snapshot) == engine


def planted_bad_case():
    snapshot = {
        "hits": 125,
        "inserts": 125,
        "evictions": 0,
        "resident_bytes": 6272581632,
    }
    good = "[qmm-dcache-stats] hits=125 inserts=125 lru_evictions=0 resident_bytes=6272581632"
    bad = good.replace("hits=125", "hits=124", 1)
    good_match = matches(snapshot, good)
    bad_detected = not matches(snapshot, bad)
    passed = good_match and bad_detected
    print(
        "R26-POINTER-GATE planted_bad_case={} good_match={} bad_detected={}".format(
            "PASS" if passed else "FAIL", good_match, bad_detected
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(planted_bad_case())
