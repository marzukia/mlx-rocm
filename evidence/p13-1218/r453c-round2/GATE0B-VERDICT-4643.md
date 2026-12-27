# GATE 0b - the route discriminator (the r453c round-2 brief, added with RULING-4502)

VERDICT: THE WIDE ROUTE IS THE EXECUTED PATH. THE BRIEF'S TARGET STANDS. PROCEED TO BUILD.

## what was run
- wrapper-OFF (MLX_ROCM_F32_LOGITS=0) phi4-mini, TWO processes (one per arm), ONE
  session (the GPU lock held for the whole pair), same wheel, 5 steady reps each
  (R70_REPS=6, the cold rep excluded), R70_GEN_TOKENS=512, R446_DECODE=1 (the
  board's decode estimator: full re-run minus a one-token prefill).
- arm A (untreated) = NO opt-out env. arm B (opt-out) = MLX_QMV_NO_WIDE=1 (the
  wide route's own kill switch, qmm.hip:4726-4728).
- wheel 7561f76800808802b65e8e639e4d7b42 (built at main 5708a002; the
  MLX_QMV_NO_WIDE reader is present in the .so). model
  /home/andryo/models/Phi-4-mini-instruct-q8full (8-bit). box marzuki-neon
  (the shared box, /var/tmp/gpu.lock.1).
- probe = the board's r452_decode_probe.py (md5 88b4a080791dde684dd0b4af1a1fc522),
  the established instrument for the graded ruler.

## measured (steady reps 1-5, the cold rep excluded)
- untreated (wide ON):  mean 72.748710 tok/s, sd 0.022957, SEM 0.010267,
  three-SE 0.030801 tok/s. per-rep 72.7755 / 72.7458 / 72.7642 / 72.7155 / 72.7426.
- opt-out (MLX_QMV_NO_WIDE=1):  mean 62.939994 tok/s, sd 0.087276.
  per-rep 63.0148 / 62.8529 / 63.0285 / 62.9591 / 62.8447.
- delta (untreated - opt-out) = 9.808716 tok/s = 955 SEM (318x the three-SE bar).
- slowdown on the fallback basis (the natural reading of the code's "+14-20% on
  dense decode", i.e. the wide route's benefit over the fallback) = 15.58%.
- slowdown on the wide basis = 13.48%.
- per-arm stream digests: BOTH arms 58e53916347f3df2 (bit-identical; the wide and
  the fallback route produce the same tokens for this prompt - the wide route is
  a memory-layout change that is numerically equivalent here, not a value change).

## the pre-registered branch
- threshold between the effect and the instrument's own repeat spread: a rate
  change inside the untreated arm's three-SE (0.030801 tok/s) = the wide route is
  NOT the executed path. the measured delta is 9.808716 tok/s = 955 SEM, far
  outside the bar. NOT the "not the executed path" branch.
- a slowdown of the order the code's own comment documents (+14-20 per cent on
  dense decode) = the route executes and the brief's target stands. the measured
  slowdown is 15.58% on the fallback basis, inside 14-20. THE ROUTE EXECUTES; THE
  TARGET STANDS.

## consequence
- the target correction (let the float32 parity projection take the packed wide
  read on the M <= 8 matvec path) is on the executed path. proceed to the R453c
  round-2 build per the brief (Gate 0 -> Gate 1 -> Gate 2), one tree per build
  (C25).

## provenance
- session.log, untreated.json, optout.json, untreated-probe.log, optout-probe.log
  in this directory. probe md5 88b4a080791dde684dd0b4af1a1fc522. wheel md5
  7561f76800808802b65e8e639e4d7b42. no code was written or built for this gate.
