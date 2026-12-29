#!/usr/bin/env python3
"""Typed arm-level answer checks shared by the R250 evidence and R250A."""

EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"
EXPECTED_STREAM_1 = "3cb65cad26f0a517"
EXPECTED_STREAM_8 = "adc48af7fc0a03dc"


def observed_digests(item):
    gate = item.get("output_gate") or {}
    one = gate.get("identity_1token") or {}
    eight = gate.get("identity_8token") or gate
    return {
        "logits": eight.get("logits_sha256")
        or gate.get("logits_sha256")
        or item.get("logits_sha256"),
        "stream_1": one.get("stream_sha"),
        "stream_8": eight.get("stream_sha")
        or gate.get("stream_sha")
        or item.get("stream_sha"),
    }


def comparison_lines(item):
    observed = observed_digests(item)
    expected = {
        "logits": EXPECTED_LOGITS,
        "stream_1": EXPECTED_STREAM_1,
        "stream_8": EXPECTED_STREAM_8,
    }
    identity = item.get("identity") or {}
    checks = identity.get("checks") or {}
    return {
        "identity_status": identity.get("status", "NOT_PRESENT"),
        "identity_checks": checks,
        "observed_digests": observed,
        "expected_digests": expected,
        "digest_comparisons": {
            key: observed.get(key) == value for key, value in expected.items()
        },
        "boolean_comparisons": {
            key: checks.get(key) is True
            for key in ("stream_1", "stream_8", "logits", "tokens_8")
            if key in checks
        },
    }


def answer_bad(item):
    gate = item.get("output_gate") or {}
    if not gate or gate.get("count") != 8 or gate.get("error"):
        return True
    observed = observed_digests(item)
    if (
        observed["logits"] != EXPECTED_LOGITS
        or observed["stream_1"] != EXPECTED_STREAM_1
        or observed["stream_8"] != EXPECTED_STREAM_8
    ):
        return True
    identity = item.get("identity") or {}
    if identity and identity.get("status") != "MATCH":
        return True
    checks = identity.get("checks") or {}
    for key in ("stream_1", "stream_8", "logits", "tokens_8"):
        if key in checks and checks[key] is not True:
            return True
    return False
