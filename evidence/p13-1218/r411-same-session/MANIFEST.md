# R411 same-session bank

Record f8c9604b78d22a4b293bfa46b863d6ab99c98d59; RULING-4458 ordered this measurement.

- FINDING.md: finding, session values, correction bases, largest member, and candidate-price status.
- analysis.json: class aggregates and every measured non-matrix kernel row.
- profiled.json and unprofiled-control.json: scrubbed payload copies.
- kernel-trace.csv: scrubbed kernel-dispatch rows used for the class split.
- profiler.log, profiled-session.log, and inflation-session.log: scrubbed execution provenance.
- RAW-FILE-LIST.json: raw paths, persistent-copy placeholders, and raw MD5 values.
- STAMPS.txt: source and UTC stamps.
- IDENTIFIER-HIT-COUNT.txt: personal-operational-identifier hit count.
- MD5SUMS: bank payload checksums.

Raw files are pre-scrub and retained outside the bank on persistent storage. Personal paths and host identifiers are replaced in banked copies. The raw regime is explicit in RAW-FILE-LIST.json.
