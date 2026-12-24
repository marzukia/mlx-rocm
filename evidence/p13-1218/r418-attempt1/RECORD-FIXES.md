# R418 attempt 1 record fixes
- RULING-4472: build/build-session.env, build/build.log, and build/symbol-scan.scan are now tracked instead of ignored working-tree artifacts.
- The accepted verdict is BUILT_NEGATIVE_BARRIER_BOUND; five arms have identical logits and stream checksums, and no defect label is carried.
- FILE-COUNT.txt is computed from tracked files at the commit; MD5SUMS includes every bank file except itself.
