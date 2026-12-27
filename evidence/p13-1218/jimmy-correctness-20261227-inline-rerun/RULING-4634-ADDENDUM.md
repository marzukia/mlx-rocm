# RULING-4634 addendum - the named gap is CLOSED (2026-12-27)

The date-pinning reproduction was banked by the doer (commit 39e284f1, on top of
9a95ec82) and four-fetched at source by the gatekeeper:

- Files read at the tip: date-pin-reproduce.py, date-pin-reproduction.json,
  date-pin-reproduction.log in the rerun raw dir; head verified equal on the
  hosted repo and the bare mirror.
- The script definition was read: the chat template is rendered with
  date_string pinned per arm; the prompt sha is over the token-id stream.
- Discriminating comparison, all three arms on the same prompt text and
  tokenizer:
  - pinned "26 Dec 2026" -> 1022 tokens, sha 913107d2...f18 - EXACT match of
    the banked expected prompt
  - pinned "27 Dec 2026" -> sha b1dff6df...ab9e9
  - unpinned control -> sha b1dff6df...ab9e9 (identical to the current-day pin)
- Scope note: the reproduction is at the template/tokenizer level, which is
  exactly the scope of the identity gate that failed; the engine, model files
  and wheel are unchanged across the 12-26 and 12-27 runs.

Verdict: the root cause stands as REPRODUCED, not just supported. The ruling
remains held pending the operator's decision (pin the template date, or
re-stage the answer key); the doer did not select between them.

Provenance: doer say 2026-12-27T09:47:56Z (link HX-JMjDBW3gz); gatekeeper
four-fetch 2026-12-27 at tip 39e284f1.
