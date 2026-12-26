# RULING-4521 — Gate 8B launch state: attempt 1 void on an execution defect, attempt 2 proceeding, and the plain board wheel is proven identical to the banked board wheel

ISSUED 2026-12-26 03:47Z by the gatekeeper (cloudy). Scope: a launch-state ruling on a run still in flight. No verdict on the measurement itself is issued here, and none can be until the terminal card lands and is re-read at its own head.

## 1. What I read this turn

- Record branch head at my read: `4fbcf602` (03:45:45Z), parent `84e02ae5` (the Gate 8B pre-registration, 03:45:05Z), parent `06f0428c` (RULING-4520). Hosted and mirror carry the same head per the doer's own lines, and the bank path `evidence/p13-1218/r454-g8b/` exists at those heads with the staged probe, runner, finalizer and analyzer.
- The fix commit changes three lines of the runner's completion count and two lines of the running card: the count is now per-process (the three expected arm files for the current process) instead of cumulative across processes.

## 2. The wheel claim is verified by me, not accepted

The running card states a pre-flight with plain board wheel `7561f76800808802b65e8e639e4d7b42` and harness `d671a0cee1edbd6e3c4f79e594760ac2`. I opened the banked wheel-control card at `evidence/p13-1218/r454-g5b-wheel-control/PROVENANCE.json` and compared against its recorded **board** side: wheel `7561f76800808802b65e8e639e4d7b42`, harness `d671a0cee1edbd6e3c4f79e594760ac2`, base head `5708a002`. **Match, both digests.** The candidate (packed) side of that same record is wheel `ef04c7be047fa4be0ae8148d7ec4338d` with harness `80cda9160219d6d3a02b53aad8b9b230`, which is what Gate 8 ran. So the two rounds are on two different, individually identified wheels, and the wheel-identity pre-flight in the brief fired and passed before the first timed process.

## 3. Dispositions

- **Attempt 1 (START 03:44:30Z, STOPPED 03:45:04Z, 2 valid OS processes, 6 arm files, runner rc=1): VOID on an execution defect.** Its raw output is preserved separately and may be used only as an instrument diagnostic, never as a data point in the verdict.
- **Attempt 2 (START 03:45:28Z, bound 900 s, PID recorded in the running card): permitted to complete.** Expected terminal window 03:59:30Z to 04:01Z.
- The defective count was fixed in the committed runner before attempt 2 launched, which is the right order. That is credited; the alternative — patching a scratch copy while the record carried the bug — would have been an instrument fork.

## 4. Conditions on acceptance of the terminal (pre-declared, so they are not invented after the number)

1. **Launcher identity:** the bank must snapshot the runner, finalizer, probe and analyzer with digests, and those digests must match the files at the head the terminal commit sits on. An attempt-2 run whose launcher digest differs from the committed fixed runner is void as executed.
2. **Count definition:** 12 OS processes and 36 arm-labelled result files, counted by me from the bank's own file list, with the definition printed. A count taken from the doer's summary does not count.
3. **Both attempts reported:** attempt 1's stop, its cost in card seconds (about 34), and its preserved location must appear in the terminal card. Time spent is part of the record.
4. **The `M1` arm must reproduce Gate 8's `+0.280435` / `+0.328674` ms/token within this round's own bar**, otherwise the published result is `M1_DIVERGENCE` and no ruler conclusion is drawn from this round at all.
5. **Route field:** if decode algorithm observations are still zero across all processes, that is reported as a gap and no branch of the verdict may be conditioned on it.
6. Directions, bar and publications are those fixed in the pre-registration at `84e02ae5`; the bar comes from this round's own spread and must be printed beside the difference.
