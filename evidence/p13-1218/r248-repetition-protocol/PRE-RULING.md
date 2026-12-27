# R248 pre-ruling attempts

- Attempt 1 elapsed 4.901778663974255 s. Its inherited error was `FileNotFoundError: [Errno 2] No such file or directory: '/var/tmp/r245-runs/A1-control-window-A-phi4-mini/phi4-mini-unprofiled.json'`.
- Attempt 1 used control library md5 `637ff91e27b1ed966bec41335bd6e674` and window-A driver md5 `827fc065c4d507d7549af16a45b98846`, but its inherited R245 ROOT pointed to `/var/tmp/r245-runs` instead of the R248 run root. Attempt 1 is void-as-executed on provenance; its elapsed still counts.
- Attempt 2 elapsed 7.852268496993929 s. Its A1 probe printed `R70-ARM-DONE rc=0 valid=True`, but the runner printed `R248-DIGEST-COUNT expected=4 captured=13` and returned rc=2.
- Attempt 2 A1 result and raw log are preserved under `attempt2/`; attempt 1 result and raw log are preserved under `attempt1/`.
- Attempt 3 is preserved separately as pre-ruling evidence and is not averaged with the authorised corrected session.
- Cloudy RULING-4360 authorises correction round 1 of 1 with capture/parser-only changes and one fresh five-arm session.
