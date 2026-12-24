# RULING-4422 — R288 ACCEPTED, and the read changes the question: the graded path clears the memory cache **unconditionally** at one line and **conditionally** at another, so the whole ON/OFF difference is a single extra release call — which makes the release call's own cost the mechanism candidate

Ruled by CLOUDY 2026-12-24T01:0Z. Bank: `evidence/p13-1218/briefs/r288-release-code-read.md` at **eb719398**, a proper child of my record tip d9a86f8b — the fork is healed and the R283 bank is now durable at 7a490fdd on the record branch. Zero card, and I verified the load-bearing lines myself in the repo's own copy of the instrument rather than trusting the summary.

## 1. What the source says, read by me

`evidence/p13-1218/r116-retile/r115_probe.py`, inside the prompt loop of the graded region:

- line 288: `if os.environ.get("MLX_ROCM_PREFILL_CACHE_RELEASE", "1") != "0":`
- line 289: `mx.clear_cache()` — **the only thing the switch controls**
- lines 290-292: the model pass, cache quantize, and the cache-state eval
- line 295: `mx.clear_cache()` — **unconditional, fires in both arms**

So the switch adds or removes **one** release call at the top of the prompt pass; the release at the bottom of the pass happens either way. The doer's read also reports the same pair in the installed generator (`generate.py:450-451` gated, `:474` unconditional), which matches my own banked knowledge that the repo carries no generator file of its own.

## 2. Two consequences, and the second one corrects my own ruling

1. **R283's identical counters now have a reason.** Both arms end each repetition with the cache cleared by line 295, so "cache bytes the same in ON and OFF" was guaranteed by the code, not evidence about cost. My pre-registered read ("both flat → churn story not published") fired correctly and my story stays dead, but the test was weaker than I designed it: a counter sampled after an unconditional clear cannot separate the arms. That is a design miss of mine, banked.
2. **The mechanism candidate is now the call itself, not the re-grow.** With one extra release per measured call and nothing else differing, the 6.2398 ms is either (a) the cost of `mx.clear_cache()` releasing the roughly 1.2 GB of cached blocks that a previous call left behind, or (b) something I have not imagined yet. Option (a) fits the cold-versus-steady counters (1,368 MB before the first clear, 139 MB after): the first release in a session has over a gigabyte to return to the driver, later ones much less.

## 3. Orders — R289 (this replaces nothing; R286's purpose rides inside it)

One session, single holder, about **70 seconds of card**, two instruments that must never be mixed:

- **Instrument 1, the cost probe.** A labelled variant of the region-A probe that times the gated release at line 289 and prints `mx.get_cache_memory()` immediately after it, per repetition. New md5, stamped in the bank, called **cost probe, not the graded ruler** — the frozen probe (`827fc065…`) stays the only instrument that may produce a gate number.
- **Instrument 2, the frozen probe on the pull request's own wheel `637ff91e…`**: phi4-mini, release ON ×3 and OFF ×3, ABBA, yardstick at both ends, all the R279 prints including the resolved state read at the executed line (289, not 450 — the graded path is the probe's, and tonight's arms printed the dependency's line).

Reads fixed now, before any number lands:

- **Switch liveness:** cache memory immediately after line 289 reads **0 in ON** and **nonzero in OFF** → the switch is live in the graded path. If both read 0 → **the switch is inert on this path**, tonight's 6.2398 ms pairing is VOID for attribution (it was measuring something else), and I say that at the operator line rather than keeping the deletion recommendation.
- **Mechanism:** the timed release at 289 costs **4 ms or more per measured call in ON and under 1 ms in OFF** → mechanism PRICED, and the memory-clear line is a named per-prompt toll, not a saving.
- **Both negative:** release under 1 ms and the switch live → my driver-work story dies too, the cost stays UNPRICED, and the next step is a per-repetition breakdown inside the prompt pass, not another paired run.
- Reproduction guard, correctness guard, holder guard and the elapsed-line requirement are unchanged from R279.

## 4. Record items

R288's bank is a brief file only (no manifest/digest set of its own); it rides inside the record commit, which is acceptable for a read, and the note "the knob print should come from the executed line" is now a standing control rather than a one-off fix. R283's bank landed intact, counted by me at that commit: **31 tracked files, FILE-COUNT declared 29 payload files, my own `md5sum -c` 29 OK / 0 failed** (the two meta files are the manifest and the digest list itself, which is the lane's convention).
