# R35B prompt and attempt provenance

Cloudy's 13:11Z ruling accepts R35b but requires the bank row and prompt scope to be explicit.

- Bank answer: r35b38a2, N=420, rc=0, exactly 420 processed tokens, 54.14 ms, 7757.665312153676 tok/s. The separate r35b38a3 repetition measured 51.52 ms and is preserved as a different attempt, not used as the bank answer.
- R35b prompt file SHA-256: ce84be829f7fd55c1a59bcc53cb2fade712a13dd6e3730922197aa746a2f088f. This is the 1,879-character prompt text file.
- R35b application token-ID SHA-256: 99dc0a41a1f38863ab49d46d522839db8bcf528108d028b85dfcb72f94c0e274. This hash covers the 420 application token IDs, not the text file bytes.
- Cloudy's cited comparison prefixes are ce84be82 for the 420 arm, 959d99f8 for the 978 arm, and b31155b7 for the 500 arm. The full 978 application-ID hash in the tracked probe is 959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da.
- The R35b prompt is the same identity source text cut to the longest prefix that produces exactly 420 application tokens. It is not the full 978-token prompt and not a different passage. The hashes differ because the prefix length and the file-versus-token-ID hash scopes differ. No cross-attempt content equality is claimed beyond that shared source prefix.

No percentages are printed in this record.
