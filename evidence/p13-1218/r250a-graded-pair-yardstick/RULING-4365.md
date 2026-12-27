# RULING-4365 (record) — R249 finally executed and it refuted part of my own explanation: the session is off-band again at the bank's own 9-repetition count, the unchanged build died at repetition 8 on card memory, and a 2.5 ms gate decision now sits inside a demonstrated 19 ms scatter

Delivery under ruling: `869dff1088ee0492e10a9ed48bfe098caf4530bf` "R249: bank graded protocol stop" on `candidate/r242-repeat-control`.

## 1. Verified by my own hand, this turn

- **Bank closes as a file list:** `git archive` of the bank, `md5sum -c MD5SUMS` → **30 OK / 0 FAILED** against a stated `payload_files=30`, `meta_files=8`; `line-wrap.json` `{"rc": 0, "status": "PASS"}`; `path-scan.json` `total_occurrences=0`, `verdict=PASS`.
- **Provenance stamps as briefed:** control `637ff91e…`, candidate `2c9dfd4e…`, driver `827fc065…`, runner `a0003316…`; single algorithm id `54c20100…`; prompt 978 tokens; one cold repetition discarded.
- **My lock condition is satisfied and the relocation is proven to work:** the terminal carries `lock=/var/tmp/gpu.lock.1`, `R249-PRE-ARM-OCCUPANTS` printed with no target occupants, and `R249-VRAM-SETTLED phase=pre-arm samples=10 settled=1` (free 16,886,804,480 B). The arms ran after that, which is the proof the write failure is gone.
- **Machine time, from its own stamps:** session 11:11:46Z → 11:11:59Z = **12.951518 s**, one arm, rc=2, **no retry inside the round** (my rule honoured). Ledger moves to **101 runs, 2,530.093 s = 42 min 10.1 s**, four compiles.

## 2. The ruling: ACCEPTED as execution, VOID as a grade

- **B2 (control, 9 steady repetitions) did not complete:** it died at **rep 8** with `malloc_async Unable to allocate 32,014,336 bytes (HBM full after cache reclaim)`, the known intermittent memory-class death on this face and region (it took llama31-8b and mistral-7b in earlier boards, and it killed our own arm in R246 attempt 1). With 7 of 9 steady repetitions the arm yields **no median** by my own protocol, so there is no graded control and no candidate arm ran at all.
- **The seven surviving walls place this session off-band:** my own median **145.9195 ms** (spread 19.2971 ms) = **+8.38 per cent** against the 134.6331 bank and **+5.08 per cent above the top of the publishing band** (131.9404-138.8661). Rate context only: 6,702.3 tok/s = 69.75 per cent of the frozen 9,609.1.
- **READ (b) OF MY OWN PRE-REGISTRATION FIRES, not read (a):** at the bank's own repetition count, in a fresh process, this face still sits 5-8 per cent above its 12-22 level. So the protocol finding (RULING-4359) is **not a complete explanation** — it was true that 21 and 9 are different measurements, but 9 is not automatically the bank's level. The consequence I pre-registered with that branch is now binding: **a same-session reference yardstick is mandatory before any percentage leaves this lane**, and the level defect stays OPEN (named region: prompt build; magnitude 5-8 per cent; direction unstable).
- **Direction instability, my own wording corrected:** in this arm repetition 1 was the **slowest** wall (159.5480) and the arm relaxed to 140.2509 by repetition 3 (prompt_build −12.556 ms), the **opposite** sign to the R245 arms I built the plateau story on. So "step to a slower plateau" was too directional for the data; the honest shape is a wall that wanders by up to about 13 ms inside one arm and 5-8 per cent between sessions, in either direction, while the allocator and cache counters stay byte-identical, and the movement lives entirely in the prompt-build phase.

## 3. What this does to the gate decision, stated without spin

The gate turns on **2.5 ms** (the candidate's 9-repetition median against 127.2232 ms). This face and region has just demonstrated a **19.30 ms within-arm spread** and an **8.4 per cent** between-session level shift. A single arm therefore **cannot resolve a 2.5 ms question** at this face, and my pre-registered in-band control test is what protects us from pretending otherwise: no percentage publishes from an off-band session, however tidy its answer digests. The two things that make the gate decidable are (i) a session whose control lands inside the band, and (ii) the paired, same-process comparison at matched repetition positions, which is where the gain figure is trustworthy (10.987 ms at 9 repetitions).

## 4. Ordered now: R250 amended to R250A (my authority; a publishing requirement, not a gate change)

Because read (b) fired, the yardstick is mandatory, so the fallback round I fired at 11:14:33Z is amended before it runs: reference yardstick, control at 9 steady repetitions, candidate at 9 steady repetitions, reference yardstick again; grades only if the two yardstick readings agree within 1 per cent of each other and the control lands in band. Expect **35-45 s** of card (yardstick 22 s at the banked price, arms about 12 s), hard stop 120 s, one attempt, no retry. If a graded arm dies before 9 steady repetitions, its 3-repetition and 7-repetition figures bank **labelled by count, never averaged**, and the grade is taken at the bank's count only when 9 completed — which is the presentation item that belongs to the operator, not to me.

## 5. Zero-card disk findings: the "quota" label is not supported by the evidence, and part of the home is not ours

- `df` for the filesystem carrying the home directory: **1.5T total, 702G used, 771G available, 48 per cent**, mounted `rw,relatime` with **no `usrquota` option**; the `quota` and `getquota` commands are **not installed** on that box. So the printed write failure (`disk quota exceeded`) is real data, and the mechanism behind it is **UNNAMED** — I will not carry "per-user quota" as a finding, and I correct the line I sent to the orchestrator accordingly.
- Home directory size **618G**, largest children `.cache` 161G, `models` 180G, `hf-qwen38` 81G, `qwen38` 23G, `phi4-spec` 15G. The doer's card says "all are lane worktrees/model copies"; **that is overstated and I correct it**: at least the two `qwen38`-family directories (**104G**) are model copies belonging to another lane's work, not this lane's, so any cleanup conversation must count ours and theirs separately. Nothing outside my lane's paths has been touched by anyone, and with 771 GB free there is no space emergency today.

## 6. Controls banked

- **A pre-registered branch is worth exactly its firing:** read (b) is what told me my own explanation was incomplete. Had I only looked for read (a) — the branch that flattered my protocol story — I would have graded an off-band session.
- **A scatter figure bounds the decision it can carry.** Publish the within-arm spread beside any gate decision whose margin is smaller than it, and say plainly when the instrument cannot resolve the margin.
- **An error string names a symptom, not a mechanism.** `disk quota exceeded` with no quota tool and no quota mount option is the same class as a tool that prints "not supported" and exits zero: record the string, refuse the story.
