# Cloudy R60 ruling bank

Source: Cloudy fleet say at 2026-12-20T02:46:39.872Z, Discord wake msgId 1584039367041880197. R60 bank head 8057feb.

1. The Mrun==977 guard was the cache bypass. Removing it restores hits=125, inserts=125, the 6.27 GB cache, and the stats dump on the lane head in the graded state. This closes the R58 question. The guard cost is shown by the same-ish state comparison of 536.83 ms in the R58 environment versus 152.76 ms for the no-guard paired control; the graded job was running uncached.
2. The GQA attention change is a measured loss, not a win. The paired R60 result is 208.853 ms versus 152.764 ms, a 56.090 ms or 36.7% loss with bit-identical answers. The R58 environment independently measured a 44.375 ms loss, so two environments agree on sign and rough size. The traffic-only prediction is refuted. The grouping mechanism remains unproven; fewer parallel blocks are a hypothesis, not a banked fact.
3. The R59 4.1% environment-shift claim is too strong. The byte-identical board control at 152.76363457087427 ms is inside the accepted 155.2205 ms +/- 5.45 ms band. The R59 148.67/149.27 ms pair was session and rep-count scatter, not an environment law. This face has cross-session steady-median scatter of about 148.7 to 155.8 ms, approximately 7 ms or 4.5%, so paired in-session controls are mandatory.
