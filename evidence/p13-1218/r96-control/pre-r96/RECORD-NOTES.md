# R94 attempt 1 record

STATUS: R94_SEMANTICS_FINDING. Four profiled runs completed in one 23-second session with one cold rep and five steady reps per run, giving ten steady reps per arm. Every profiler gate passed. Occupancy measured one workgroup at 60,420 B and two at 32,768 B; the built kernels used 159 and 164 VGPRs. The candidate launcher printed dynamic_smem=32768.

METHOD: current-a, candidate-a, current-b, candidate-b alternated in one session. Walls and identities remain in r94-results.json. The terminal has no speed sentence or percentage. Attention values come directly from kernel-name trace rows, not wall subtraction.

PROFILED_DIGEST_CONTEXT: all four profiled arms share the moved logits digest 4ffaaad456bacc7412b603ab74b53b566fb1c9577661f53b483bbb919a3b53c7. The strict pre-registered any-logits-digest-move read therefore fires and the status is R94_SEMANTICS_FINDING.

ANALYZER_RECORD: the first analysis preserved a scripting error in analyze-debug.log. The corrected analysis completed with rc=0 in analyze-final.log and analyze-scrub.log. No measurement was changed by that correction.

SCRUB: SCRUB-PRE.md preserves pre-scrub digests. Content-only path and identifier scrub replaced host and user paths and renamed trace directories to gpu. Git authorship is unchanged.
