# R40r paired 2x2 provenance

STATUS: R40R_MEASURED; LEVER_EVIDENCED_DEAD; STACK_LIVE_CANDIDATE=false.
SOURCE: candidate commit 49782295e401f0f9c8c5f781bae7672a0dc18115; parent restore commit 573233c96e954578636116f867351707b407f989; PR tip ff7bb2589018cc079e375d65d5d44e89dc19fffc; banked repair source 95e085ccac3b38eb863db3bffa9d80bf49b71322.
SOURCE_CHECK: only mlx/backend/rocm/flash_attention_wmma.hip differs from the PR tip; QMM matches the PR tip; the candidate flash blob matches the banked R162 repair.
WHEELS: candidate d00a330240ab84829ac26c754ee7df49; PR control 637ff91e27b1ed966bec41335bd6e674.
SESSION: start 2026-12-21T22:06:52Z; done 2026-12-21T22:10:28Z; elapsed 216 s; cap 300 s; cap_stopped=0; decode=FROZEN.
SHAPE: phi4-mini at the graded 978-token prompt; 10 reps per arm; cold excluded; steady n=9 per arm.
CANDIDATE_NOFLAG: median 151.67268412187696 ms; spread 28.368390165269375 ms; valid=true; output_gate_pass=true; hits=1125; inserts=0; evictions=0.
CANDIDATE_FLAG: median 142.22420612350106 ms; spread 112.21314896829426 ms; valid=true; output_gate_pass=true; hits=1125; inserts=0; evictions=0.
pr-noflag: median 149.73532012663782 ms; spread 15.72665385901928 ms; valid=true; output_gate_pass=true; hits=1125; inserts=0; evictions=0.
PR_FLAG: median 150.33084712922573 ms; spread 9.370060870423913 ms; valid=true; output_gate_pass=true; hits=1125; inserts=0; evictions=0.
OUTPUT_PINS: every arm generated [976, 88835, 540, 52186, 382, 261, 9800, 3675]; stream adc48af7fc0a03dc; logits db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4; top1 41.258445739746094; top1_minus_top10_margin 3.811767578125.
PRIMARY_READ: PR noflag 149.73532012663782 ms minus candidate flag 142.22420612350106 ms = 7.511114003136754 ms; the pre-registered threshold is 12 ms.
ALTERNATE_READ: PR flag 150.33084712922573 ms minus candidate flag 142.22420612350106 ms = 8.106641005724669 ms; also below 12 ms.
VERDICT: all four output gates passed, but the primary gain is below 12 ms; the lever is evidenced-dead and the stack is not a live candidate.
RAW_ORIGINALS: preserved on the remote host; publication copies are content-scrubbed only; git authorship is untouched.
