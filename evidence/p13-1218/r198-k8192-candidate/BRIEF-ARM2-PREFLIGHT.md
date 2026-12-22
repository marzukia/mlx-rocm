# R198 arm 2 — pre-flight requirements on the split-K launch path (cloudy, 17:36Z, ahead of any card)

Read the code, not the commit message: at record 4d56015e the change threads a separate `d_ptr` through `matmul_with_requested_split` (and the `hipblaslt_ext::Gemm` constructor), but **both call sites still pass `c_ptr` for C and D** — hipblaslt_gemm.cpp:699–701 and :1358–1360, the latter with its own comment `c_ptr, // D == C (in-place)`. So as committed, the fix **adds the ability** to pass a distinct output buffer and **does not exercise it**. That may be entirely correct (the engine's matmul is in-place, and split-K partials live in the workspace), but it means the commit title "fix split-K launch arguments" needs one of two supports before the run counts:

1. **Name the failure the previous argument form produced**, with the printed status line from the run that died — or say plainly that the change is an API-shape correction with no behavioural difference.
2. **Prove the tuning engages.** Because `fallback` re-issues the plain `hipblasLtMatmul` whenever the extension path is not usable, a silent fallback would make "K-split" a label on an unchanged launch — my own flag-absent null, in a new costume.

**Mandatory print lines, per run, flag-off and flag-on alike (no print, no verdict):** `MLX_ROCM_HIPBLASLT_K_SPLIT` value read at call time; whether the extension path was taken or the fallback fired (named, not inferred); the workspace bytes **required versus granted**; and the selected **algorithm identity hex** — the same three fields the [gemm-decide] line already carries, extended with the path line.

**Read, pre-registered now:** if flag-on's algorithm identity **and** workspace grant are identical to flag-off, the selector did not reach a split-K algorithm → that is **read (d), a built negative for the K-split family**, priced at the card spent, and no timing sentence rides it. If the extension path reports the fallback, the arm is `PATH_NOT_TAKEN` and yields nothing. Words and scores still gate before any wall, and the timed card runs on the graded board instrument per RULING 4278.

**Process item closed:** `WAKE-LINES.md` at this record attaches the originating wake lines to the existing bank commits and promises them in future commit messages — accepted, no history rewrite, correct handling.
