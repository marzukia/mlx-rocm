# P13.2b round 5 terminal (the (d)+(e) fixes + the semantic finding, 12-18 19:00Z)

The cloudy 17:43Z ruling (the arena sizing ruled + the fix build authorised) executed: the (d) fix + the bounded-spin assertion built, the (e) defect found + named + fixed, the full matrix run. The capture lever now records and replays cleanly, but the replay is semantically wrong for the step-indexed KV/attention/rope. The terminal carries the finding for his ruling.

## The (d) fix (verified)

The HipEvent::wait skip under g_decode_capturing (the record eval's Synchronizer event completes at graph execution, the replay). The r5a3 + r5a6 debug runs: the [evwait] enter (g_decode_capturing=1) -> skipped, both faces; still_spinning=0. The r4a1 1.093B-spin class does not reproduce. The bounded-spin assertion (100M spins, the throw) ships in the same build (the strings count 1, the g2 gate).

## The (e) defect + fix (the end_record failure)

The r5a3: the decode_capture_end_record(0) returns False on both faces. The [cap] pre-end last_error=907 (the hipErrorCapturedEvent: 'operation not permitted on an event which was last recorded in a capturing stream') -> the EndCapture failed 901 (the hipErrorStreamCaptureInvalidated).

The taint source (the r5a5 discriminator, the [evrec-cap]/[evcomp-cap] prints): the Synchronizer's hipEventRecord on the capturing stream is immediately followed by a hipEventQuery rc=907 under capture. The allocator taint candidates refuted (zero [reclaim-cap]/[free-cap]/[malloc-cap] lines under capture). The taint = the array::is_available() check (array.cpp:137, the status==evaluated && event().is_signaled() class) running BEFORE the wait (the (d) fix's skip is in the wait, too late).

The (e) fix: the Event::is_signaled() capture-aware branch (under g_decode_capturing report not-signaled without the query; the non-capturing path untouched). The r5a6: the end_record ok=True, both faces; the 9/9 replays ok=True.

## The full matrix (the r5a6, the wheel f961986)

One session, 5 runs, one wheel (the so md5 per arm). All 5 arms rc=0.

| Arm | Wall (ms/step, the med) | Stream |
|---|---|---|
| phi4 base | 13.4365 | 0039dcf61bea65f8 (the banked D, the identical) |
| phi4 both | 0.0782 | a5aab474b6ff34d7 (MISMATCH) |
| l31 base | 13.7279 | 9669b78a5f399e43 |
| l31 both | (the replay class) | MISMATCH (the same class) |
| phi4 arena | 19.8347 | 0039dcf61bea65f8 (the identical) |

The pool overhead (the A net): 19.8347 - 13.4365 = 6.40 ms/step (the +6.35 class, the fresh measurement). The both wall 0.0782 ms/step = the 172x replay class, but it sits on a degenerate stream (the r5a6 both arm, the 326 fixed-point class), so it is not a performance number by construction (the honest line: zero demonstrated speed gain today; a working record/replay mechanism whose output is wrong). Note for the arithmetic: the phi4 base wall in r5a8 is 14.7277 vs 13.38 in the a3/a4 class (the 8-10% cross-session on the same face, the reason any net claim had to be in-session paired). The l31 per-step need: 4,103,936 B = 3.91 MB/step (the honesty note (a) closed: measured, the ~1.3x phi4 estimate not needed).

The g1 gate FIRES: the stream SHA mismatch on both faces (the defect class per his gate: any byte changed = read (d) again).

## The semantic finding (the r5a8 KV-state localizer)

The per-step KV dump (the keys buffer shape + the offset + the keys hash):

- The KV buffer is (1,8,1024,128) (the 1024-slot class; the prefill uses 978 slots; NO growth in the decode window).
- The base arm: the offset increments per step (979, 980, ... 988), the keys hash changes every step.
- The both arm: the record step matches the base (the ksha 9732e7775f51, the offset 979). Then the replay WRITES TO THE BAKED-IN SLOT 978 (the record step's KV slot; the prev index is baked into the recorded slice assignment) and READS THE FROZEN ATTENTION RANGE (the 0-978 mask; the cache.offset frozen at 979 on the Python side) AND THE FROZEN ROPE OFFSET (the 978; the nn.RoPE offset=cache.offset int argument baked into the recorded mx.fast.rope primitive). The keys hash changes at the replays 1-2, then FREEZES at b72fc4e72e65 from step 4 (the fixed point).
- The tokens: 88835 540 326 326 326 ... (the record step + the first replay happen to match the base - the argmax robustness class; the divergence at token 3 (the 326 vs the base 52186); the degenerate constant from there).

The root cause: the capture approach injects ONLY the token id (the mx.array([[cur]]) at the arena offset 0), but the KV cache update (the prev write index), the attention mask (the 0-offset range), and the rope (the offset) are STEP-INDEXED (they increment each step). The deterministic arena stabilizes the buffer ADDRESSES, not the step-dependent INDICES. The recorded graph re-executes the record step's indices for every replay.

The consequence: the capture lever, as wired (the token-id-only injection), is semantically broken for the step-indexed KV/attention/rope. The replay is fast (the 0.078 ms/step class) but wrong (the stream mismatch, the defect class). The net read (the >= 2 ms/token main-line gate) CANNOT be applied (the output is not bit-identical).

## The fix class (for his ruling)

1. Inject the step-indexed parameters at replay time (the hipGraphExecUpdate with the updated prev/mask/rope-offset kernel parameters, not just the token id) - a larger design change (the graph parameter update class).
2. The fusion lever (the per-layer batched kernel) avoids the step-indexing entirely (the whole step in one kernel, no per-step KV write/attention/rope index) - the main-line candidate stands.

No further capture work until he rules (the standing discipline; the spin + the taint are fixed, the semantics is the open item).

## The C7 scrub (his 17:43Z item 4)

The 2 tracked tracebacks (the personal-path class) scrubbed to the relative form (content only, the git authorship untouched, the b2a4650 commit). The tree scan re-run: the actionable families 0 hits (the personal-path 0, the personal-hostname 0 (the one org-handle hit = the op-order-12-09 CODEOWNERS, the given class), the guest-detail 0, the personal-domain 0, the tailnet 0, the personal-email in tree content 0). The upstream-sample-IP class = 7 tracked lines in the upstream-shaped distributed sample code (counted-not-actionable per his item 5).

## Provenance

- Wheels: 14cd4e1c (the (d) fix), ffc91bf (the instrumentation), 84dc53d (the taint discriminator), f961986 (the (e) fix). So md5: cdff0202 / 787e828e / f0a682a5 / 7d405d81.
- Sessions: the r5a1 (the first matrix, the old runner), the r5a3 (the debug matrix), the r5a4 (the taint run), the r5a5 (the taint discriminator), the r5a6 (the full matrix, the (e) fix), the r5a8 (the KV-state localizer).
- The raws: the evidence/p13-1218/p132b/r5a1 + r5a3 + r5a8 (tracked, path-clean). The GATE-CHANGELOG row banked.
