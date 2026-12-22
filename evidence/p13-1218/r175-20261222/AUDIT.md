# R175 digest audit

Source head `4eb9904152304aa21f59976e105f1796e27c2716`; comparison head `7bd6c0e89e4cf911c658958c03786e6020004142`; old bank `evidence/p13-1218/r174`.

- `build/attempt1/build.env`: SCRUB_REGIME_PAIR; regime AGENT_HOME_IDENTIFIER_SCRUB; pre 603e0a0b41864d918af6f9b3da840ceb; post ddb75b7eb53558ca7249313a14dbdae8; exact-path last commit NONE; matching committed copy NONE; matching-copy last commit NONE.
- `build/attempt1/build.log`: SCRUB_REGIME_PAIR; regime AGENT_HOME_IDENTIFIER_SCRUB; pre 78890c0b5699096c73719d42b7cff4d8; post dc509fcca099385645788b19fbbb97b9; exact-path last commit NONE; matching committed copy NONE; matching-copy last commit NONE.
- `build/attempt1/terminal.md`: STAMP_DRIFT; regime NONE_IDENTICAL_BYTES; pre 48ec4f6976d20e09664f1508e3055a16; post 48ec4f6976d20e09664f1508e3055a16; exact-path last commit NONE; matching committed copy NONE; matching-copy last commit NONE.
- `build/attempt2/build.env`: SCRUB_REGIME_PAIR; regime AGENT_HOME_IDENTIFIER_SCRUB; pre 8b07b50d889200a17a979e837d003d02; post 008de06e5a445167d7e01c3f420560bd; exact-path last commit NONE; matching committed copy evidence/p13-1218/r174-admission/build.env; matching-copy last commit 950ee8d0b974f41b4745a3c73679acb2313b618d 2026-12-21T17:27:43+11:00 R174 admission bank.
- `build/attempt2/build.log`: SCRUB_REGIME_PAIR; regime AGENT_HOME_IDENTIFIER_SCRUB; pre 45ff84eb97568d3bca3b4ab1be668a82; post d29c4dda6abed1e68b1b589c5595179d; exact-path last commit NONE; matching committed copy evidence/p13-1218/r174-admission/build/build.log; matching-copy last commit 7402731f38764c607360e3b1f786bc6345af7d6b 2026-12-21T17:27:49+11:00 Bank R174 build log.
- `build/attempt2/terminal.md`: STAMP_DRIFT; regime NONE_IDENTICAL_BYTES; pre 1924a365eaa96f24be184e50f7573451; post 1924a365eaa96f24be184e50f7573451; exact-path last commit NONE; matching committed copy evidence/p13-1218/r174-admission/build/terminal.md; matching-copy last commit 7402731f38764c607360e3b1f786bc6345af7d6b 2026-12-21T17:27:49+11:00 Bank R174 build log.

All six exact paths are ignored by the build-directory rule and have no reachable commit. Raw host files remain outside the repository.
