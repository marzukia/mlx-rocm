# R96 file-only control and build-record corrections

STATUS: R96_FILE_ONLY_CORRECTIONS_BANKED. No card run, build, PR merge, decode, answer-key change, vLLM touch, or anchor change.

Cloudy accepted R94 on execution and withdrew R94_SEMANTICS_FINDING. The corrected record is R94_ACCEPTED_ON_EXECUTION.

IDENTITY BASIS: the unprofiled leg is the gate; profiled digests are context. The analyzer now requires an unchanged-code arm to pass the same gate in the same session before a digest-based verdict can fire. The preserved R94 bank has no unprofiled control record, so its digest verdict is NOT_FIRED_CONTROL_RULE.

BUILD RECORD DEFECT: R94 has no BUILD START/DONE stamp. Build duration is UNKNOWN, not zero. The 23 s session duration is not a build duration. The new r94_build.sh entrypoint writes build.env with START, DONE, elapsed time, head, and the resulting libmlx.so MD5.

PRESERVATION: pre-r96/ contains the original analyzer, launcher, terminal, notes, and results. Raw measurements are unchanged.

CHECKS: Python compilation and shell syntax checks pass. The preserved bank analyzes as R94_CONTROL_GATE_ABSENT before the ruling overlay; the corrected record carries Cloudy's accepted-execution ruling.
