# ROUND 15 code read (cloudy 01:12Z ruling, item 5): the installed package, file:line

The read is at the INSTALLED package (the venv site-packages, not the source
tree), per the standing rule on naming calls (quote the docstring/definition).

## 1. Where the prefill logits shape (1, 978, V) is produced

`mlx_lm/models/phi3.py`, `class Model` (the phi4-mini model class):

- line 194: `self.model = Phi3Model(args)`
- line 196: `self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)`
- `__call__` (lines 198-209):
  - line 205: `out = self.model(inputs, cache)`
  - line 206-209:
    ```python
    if self.args.tie_word_embeddings:
        out = self.model.embed_tokens.as_linear(out)
    else:
        out = self.lm_head(out)
    return out
    ```

The model forward returns the FULL (1, 978, V) logits at the prefill shape -
the projection is computed at EVERY position. There is NO last-token-only
path or flag in the model definition (the `__call__` takes only
`inputs` + `cache`, the definition quoted above).

## 2. The upstream library's last-token-only consumption

`mlx_lm/generate.py`, `generate_step`, the inner `_step` (lines 408-415):

```python
            logits = _model_call(
                input_tokens=input_tokens[None],
                input_embeddings=(
                    input_embeddings[None] if input_embeddings is not None else None
                ),
            )

            logits = logits[:, -1, :]
```

The upstream library computes the FULL projection and then DISCARDS all but
the last position (`logits[:, -1, :]` at line 415). The `generate_step`
docstring (lines 314-343) documents `logits_processors` (the functions that
take tokens + logits) - there is NO flag to skip the full projection.

## 3. The implication (the fix class, per the acceptance gate)

The acceptance gate (cloudy 01:12Z item 6): the output streams must stay
identical and no new answer-key rows - the fix may reduce work, it may not
change what is computed downstream. The last-token-only projection is the
structural lever: at the prefill step, compute the projection ONLY on the
last row (the 1-position shape, the arm-B class) instead of all 978
positions. The downstream consumer (the argmax / the `logits[:, -1, :]`
class) sees the same last-position logits - the output stream is unchanged;
the 977 unused full-position rows are the removable work (the round-15
excess, the pre-registered read branch 1). This is a WORK REDUCTION, not a
precision change (the 12-18 precision ruling is satisfied: no dtype move,
the f32 width of the last-position projection is unchanged).

## 4. The round-15 results (r15a1, 3 arms one per process, 01:13:42-01:13:51,
the so 7d405d81 same-content, the tool b06f2dcb)

- Arm A (the projection at the PREFILL shape, all 978 positions, its own
  device-wide completion sync, 10 calls): per_call 102.6246 ms (the median
  101523.47 us = call 1.99 + sync 101521.48).
- Arm B (the projection at the LAST-POSITION shape, 1 row, 30 calls):
  per_call 3.9370 ms (the median 3936.79 us).
- Arm C (the no-op floor, 30 calls): per_call 0.0004 ms.
- THE PRE-REGISTERED READ APPLIED (branch 1): A (102.62 ms, the ~90-100 ms
  class) and B (3.94 ms, the ~4 ms class) -> THE EXCESS IS THE
  FULL-POSITION PROJECTION (102.62 - 3.94 = 98.68 ms of removable work on
  the standalone class); the fix is a work reduction (compute the logits
  the generation actually needs - the last position); the phi4 prefill
  wall (the r14a8 in-session REF 208.8275 ms, the in-model LMHEAD_M row
  90.5547 ms) lands 208.83 - (90.55 - 3.94) = 122.22 ms - PAST the 80
  milestone on that face (the 127.22 ms target, the 12-18 class; the
  102.62 vs 90.55 = 12% standalone-vs-serialized difference is named, the
  in-model row is the citation). The B arm (3.9370 ms) matches the t4110
  arm A (3.9628 ms) at 0.65% scatter - the decode-shape class is
  reproduced. NO SPEED SENTENCE (the standing instrument rule).
