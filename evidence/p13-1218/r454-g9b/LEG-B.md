# Gate 9B leg B — timing definition at f10ff3b

- Commit evidence: `git -C <HOME>/llama.cpp cat-file -t f10ff3b` returned `commit`; the source was read with `git show f10ff3b:...`, not from the newer checkout.
- Sampling call: `tools/server/server-context.cpp:4851-4852` has `scoped_timer timer(t_sampl, n_sampl);` followed by `id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);`.
- Token counter: `tools/server/server-context.cpp:4860-4862` reads `t_now = ggml_time_us();` and then `slot.stats.n_gen += 1;`.
- Evaluation timer: `tools/server/server-common.h:481-484` defines `update_gen_last()` with `t_gen_last = ggml_time_us();`; `tools/server/server-common.h:496-504` defines `t_gen_us()` as `t_gen_last - t_prompt_last` and `t_gen_ms()` from that duration.
- Printed evaluation speed: `tools/server/server-context.cpp:784-800` has `print_timings()` assign `t_gen_total = stats.t_gen_ms();` at line 786 and print `eval time` with `t_gen_total` and `stats.n_gen` at lines 798-800; `tools/server/server-common.h:507-510` defines `n_gen_steps()` as `n_gen - 1` and comments that the first token is free.
- Answer: yes — after the first-token boundary, the sampling call is inside the interval whose timestamps become the printed evaluation speed; the first token is explicitly excluded by `n_gen_steps()`.
- Source review is zero-card and changes no anchor, board row, answer key, or engine file.
