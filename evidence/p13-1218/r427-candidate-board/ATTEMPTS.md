# R427 attempt history

- Attempt 1: the launcher looked for the old probe filename and the tracked manifest used the wrong field order. It stopped before any face ran. Preserved in attempt1/.
- Attempt 2: the phi4 output gate raised NumPy NameError after the timing reps. The other six faces completed. The run returned rc=1. Preserved in attempt2/.
- Attempt 3: the module-scope NumPy import was fixed. All seven faces completed with rc=0, and the phi4 output gate passed. Preserved in attempt3/.
- No failed attempt was used to improve a graded number. The MOVED verdict comes from attempt 3 and is reported without averaging away the outside-band faces.
