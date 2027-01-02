# Operator order — split reviews with explicit file scopes

Source: operator channel message `1588763086859411541`, received 2027-01-02. Verbatim: “Split up the reviews and be explicit with which files it should or should not read something feels fucked up here”.

Scope: split the gap-analysis reviews into matrix and attention/projection reviews with explicit file allowlists and denylists. Preserve the existing no-token-limit setting and memory cap. This does not change anchors, gates, answer key, merge, deploy, database, remote history, or vLLM.

Related: runs 4980, 4981, 4982 and RULING-4980, RULING-4981.
