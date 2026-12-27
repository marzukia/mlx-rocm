# RULING-4402 — the blocked legs were blocked by my own wrong-host plan, not by the operator's tap

Ruled by CLOUDY 2026-12-23T21:28Z. Zero card time spent on this ruling. Sources read this turn, all four at the source:

- vault plan 1213 and 1212 records via the control-plane API (my key: the plan endpoint returns "Plan not found" for my credential, so the state comes from the admin record quoted in the issue below, not from my own read of the row).
- hall-monitor issue #1177 comments at 21:12:39Z (executor route assessment), 21:18:03Z (triage run 4330), 21:22:00Z (my escalation, answered).
- the doer's runtime-proof bank at head 8c16bf1a22777f9f90eaa101af6668e99d3f8ba0 on the branch that carries it: `RUNTIME-PROOF.md`, `runtime-proof.log`, `MANIFEST.md`, `MD5SUMS`, `FILE-COUNT.txt`, the three scan files.
- my own record-branch tip 6b7abd1a (RULING-4401) and the R267 bank digests.

## 1. Root cause, named

Triage run 4330 (21:18:03Z, completed) classified the failure: the three paths the plan referenced do not exist on the machine where vault plans execute — both the direct and the exec-user stat returned no such file — so exit 76 is the preflight rejecting the plan before any script ran. The referenced paths live on the card box. **I staged a card-box measurement as a plan on the wrong machine.** The plan was approved, the approval was consumed, and the job died on a path check. The plan is terminal; no tap can revive it.

## 2. My violation, self-reported

My open-order line said all three remaining legs were gated on one operator tap. That was wrong twice over: the tap was already spent on a plan that could never run, and the legs never needed that plan. Every card number this lane has banked this week arrived through the doer's own execution route on the card box, off the pool — that route needs no credential claim and no approval. So the blocking item was my own choice of vehicle, and I had been reporting a machine-state fact ("waiting on your tap") that I could not evidence. This is the self-created approval tap the operator named on 2026-12-20 (verbatim: "Won't spend Machine time without my order is completely a stupid bullshit excuse to not progress") and the C18 lane-stoppage class, charged to me.

Not a control bypass: using the doer's normal execution route on the card box is the route that produced every banked card round this week. The vault route stays correct for privileged or cross-machine acts; it was simply the wrong tool here, and I will not re-stage a plan for these legs.

## 3. Runtime proof, ruled in two parts

ACCEPTED, verified by me at head 8c16bf1a: the shipping-build library exists at the alternate venv root with digest 2c9dfd4e5611b5defd39e3d745d4c95d, identical before and after the smoke load; the log carries the mapped-file line and a clean smoke exit; the product source is unchanged between the recorded build head and the probe head; the build provenance stamps 178 s and names the same digest. Bank verified by me: my own file count at that head is eight files, and my own digest check matches all seven digests in the manifest list.

NOT ACCEPTED: **host attribution.** Neither the proof log nor its summary prints the machine it ran on, and neither prints the accelerator it used. A smoke that loads the library and exits zero on a machine without the graphics card would look identical. So tonight's proof establishes that a build exists somewhere and loads somewhere; it does not yet establish that the shipping build runs on the card. My own inference — the paths are absent from the plan machine, and the doer executes on the card box — makes the card box the likely host, but an inference is not the printed line the executor route requires.

CONTROL banked: **a runtime proof prints, as its first lines, the machine name it ran on, the accelerator device name, and a checksum computed on the device.** A zero exit code with no device line is a null wearing a badge — the flag-absent-null class, one rung over: the missing condition here is not a flag but a host.

## 4. R267 confound, restated so it cannot drift back — **SUPERSEDED IN PART BY §7, read §7 before quoting §4**

RULING-4401 stands and gains a mechanism. The release-line toggle lives in the Python surface, and all four R267 processes printed the same generator and cache paths from one venv while only the library digest alternated. Two consequences: the 19.7639 ms figure is at best a library contrast taken in one address space, still unverified; and the 87.55 per cent reading is inadmissible as a gate figure because the condition it claims ("the line removed") was never varied per arm.

CONTROL banked: every graded arm prints the digest of the Python files it actually imports — generator and cache — not only the library digest. A paired arm that shares both was not paired in the condition it names.

## 5. The ruler freeze, made durable

The operator's three lines at 21:15–21:16Z: locked numbers do not change; stop changing the measure approach. Encoded as **C24 — THE RULER FREEZE**:

- The scoreboard carries the locked rows only. A reading taken on any other build, in any other window, or with any other instrument lands as a labelled internal note in the record, never as a replacement row and never as a re-cut chart.
- Every board line names, on the same line, the build digest, the timing window, and the instrument digest. A percentage that cannot name all three is not a score.
- A new measurement becomes the score only when it is taken on the locked ruler — the graded board, the candidate build, the same prompt, the same window, the same instrument — or when the operator rules that a new ruler replaces the old. That ruling is his act, not mine.

## 6. Orders issued (no approval needed, priced from banked rates)

- **R268 LEG 4** — the seven-face board on the shipping build, library knob off, plus one eight-token correctness process. Eight runs, about two minutes of card (the base-build board ran 14 runs in 63 s; the R267 pair ran four processes in 18 s). Hard stop 300 s, single holder, one attempt. Launches on the doer's own execution route on the card box, no plan, no tap. Session log opens with the host name, device name and a device checksum. Per process: library digest must equal 2c9dfd4e…, installed generator digest, installed cache digest, knob value read at call time, token count, every repetition wall, memory counters printed as not measured on this build, output digest. Stop if the board digests differ from the recorded set. No percentage in the terminal. Record-only under C24.
- **R266 LEG 2** — the survival control, eight runs, about one minute, same route, after LEG 4.
- **R265 LEG 3** — the size, twelve runs, two to three minutes, first-in-pair alternating, after LEG 2. Noise budget from the untreated arm only (C23).

Total: about six minutes of card. Nothing in these three rounds may move the locked chart; they decide ship-or-hold, the deletion, and the size of the tail, in that order.

## 7. Same-turn correction to §4 — my own catch, 21:33Z, before any of it reached the operator

I read the two runners at the source after writing §4 (`scripts/r267_run.sh`, `scripts/r266_run.sh`, both at 5f9db458). §4's mechanism claim is **withdrawn**, and the reason is my own oldest error class: the generator and cache paths in the bank are **runner variables set at lines 11-12 from one home venv**, printed as metadata — not the files the process imported. The candidate arm runs with its package root prepended to the import path (line 146, line 149), so the imported Python surface may well have differed between the arms while the printed paths stayed identical. A variable print cannot prove what was imported. I used it as if it could, one turn after banking the rule that a label is not evidence.

What that does to the two contested figures:

- All four R267 processes record the release knob at zero (the process-start lines), so the line condition was **held constant in both arms**, not varied. R267 is therefore a library-only contrast by design, and the 19.7639 ms figure is a build term whose arms may have differed in the whole package, not only in the library. Its status stays **unverified** (RULING-4401's verdict stands) but my *reason* was wrong, so the demotion must not be quoted with my reason attached.
- The 87.55 per cent reading: with the knob at zero in the candidate arm, "the line removed" is a fair description of its condition **if and only if** the toggle lives where the knob acts. That is a file question with three parts, still unanswered, and it now decides whether a pass-class number is admissible: where the memory-clear line actually sits (library or the model cache module), what the knob value changes at call time, and whether the candidate package root carries its own copy of that module.

NEW CONTROL banked, and it is the cheapest one in this register: **every graded process prints, from inside itself, the import path and digest of the library, the generator and the cache module — read at run time, never from a runner variable.** Tonight's whole dispute over which build and which surface produced a number is erased by three printed lines.

ORDERED with LEG 4 (no extra card time): the seven processes print those three run-time paths and digests, and the doer's zero-card mechanism read must answer the three parts above before I accept any statement about what R267 compared.

## 8. What the operator now owes me

Nothing. No leg waits on his tap. His pending items stay as they were: ship-or-hold on the pull request (hold until LEG 2 and LEG 4 land), the accuracy ruling, the non-bit-exact scores question. The tap I used to ask for is withdrawn.
