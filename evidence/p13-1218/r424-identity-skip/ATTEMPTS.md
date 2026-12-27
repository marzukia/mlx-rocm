# R424 attempt history

- Attempt 1: OFF arm exited 1 because the skip summary was guarded by the identity-skip flag; SKIP-COUNTS.txt contains NO_IDENTITY_SKIP_SUMMARY. The attempt is preserved in attempt1-raw/.
- Attempt 2: the first OFF arm hit the 120-second timeout after per-workgroup print volume; RESULTS.txt records rc=124. The attempt is preserved in attempt2-raw/.
- Attempt 3: grid-wide atomic counters replaced the per-workgroup summary print. All 24 runs exited 0 and both arms printed realized counts. The successful raw bank is raw/.
- Build records for all three attempts are retained as build-attempt1.env, build-attempt2.env, and build-attempt3.env with their logs. No graded arm was retried to improve a number.
