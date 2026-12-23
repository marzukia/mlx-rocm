# R240 position-term and witness protocol

POSITION_TERM=P; DEFINITION=FIXED_BEFORE_RUN; STATE_WITNESS_REQUIRED=NONE; REBUILD=NONE.

The four measured arms are A1 (pin-on), B1 (pin-off), B2 (pin-off), A2 (pin-on). Early position uses A1 and B1; late position uses B2 and A2. P is the late-minus-early difference of pooled steady wall means from raw per-repetition walls. Warm-up and the separate closing control are excluded from P and from every pooled statistic. The driver prints early and late arm labels, means, and P in milliseconds.

Headline statistics pool 42 steady walls per state and use robust sem = 1.2533 x MAD / sqrt(n). Delta is pin-off median minus pin-on median. Read (a) requires negative delta with absolute delta exceeding both P and 5 delta-sem; read (b) requires positive delta exceeding both P and 5 delta-sem. Read (c) is UNRESOLVED when delta is smaller than P or absolute delta is under 5 delta-sem. Read (d) is the closing-control deviation gate. Read (e) fails the session when any arm's logits digest differs from its state partner: pin-on 61910038c4ea78bc9e05665e9793c936b313203746559542e869fbc31362fff5 or pin-off 0cf157f224c2d57bc7c9d1d42c989d8881e752404ab25983bc83d26b9057dda6.

No INJECT-POINT or pipe-algorithm witness is required on this dt=2 face. The driver retains pipe counts as information only. Every arm also records steady walls greater than twice its own median, their values, and the outlier-cut median when non-zero.
