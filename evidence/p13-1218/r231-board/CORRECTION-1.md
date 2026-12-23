# R231 correction 1

ATTEMPT_1=stopped before any GPU arm because the driver imported fcntl again in finally, making it local before the initial lock call. The preserved run-plan is in attempt1/run-plan.json; no face started and no model result exists.
CORRECTION=remove the redundant inner import so the module-level fcntl binding is used. The driver is committed and pushed without rebuilding the Candidate A wheel. Attempt 2 uses a fresh run root and the same banked references, wheels, prompt override, and 1080 s cap.
STOP=one correction round is allowed by RULING 4342. No third run is permitted without a new ruling. Attempt 1 machine time is retained in the ledger even though no GPU arm ran.
