# R274 timed-region read — zero card

STATUS=RULER_QUESTION_OPEN_PENDING_R275; CARD_SECONDS=0; PERCENTAGE=NOT_COMPUTED.
LOADED wheel_so_md5=2c9dfd4e5611b5defd39e3d745d4c95d; prompt_sha256=959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da; prompt_tokens=978; eight_token_digest=adc48af7fc0a03dc61fd2322b23ee53bd6b0a3f47bb8be235a6fc271d7e83c15.
PROGRAM A bracket: r115_probe.py:278 `with mx.stream(generate.generation_stream):`; lines 284-295 prompt loop with actual batch 977 and configured cap 2048; lines 298-310 sampler/async eval/first-token wait; line 311 `return [token], phases`.
PROGRAM A outside: model loading, tokenizer/encode, counter and holder observations, and the separate eight-token output gate after timed repetitions.
PROGRAM B bracket: harness/run.py:252-257 `return [int(tok) for tok, _ in generate_step(out, model, max_tokens=gen_tokens)]`.
PROGRAM B generate_step: lines 438-474 prompt loop with configured prefill_step_size=2048 and actual batch 977; line 394 sampler selection; line 429 sampler call; line 485 first-token wait.
PROGRAM B additional inside region: lines 481-483 pre-yield next-token _step and async eval; line 491 post-yield `mx.clear_cache()` when the list comprehension exhausts the generator at n=0.
PROGRAM B outside: model loading, tokenizer/encode, counter and holder observations outside the timer, and the separate eight-token output gate after timed repetitions.
REGION_DIFFERENCE=DIFFERENT; A returns before the generator's pre-yield next-token computation and post-yield cache release; B includes both.
DISCRIMINATING_PREDICTION Match B to A by removing the pre-yield next-token _step/async eval and the post-yield cache release from the timed path, leaving the prompt loop, sampler, and first-token wait unchanged. B's wall moves by approximately 17.5 ms toward A. If the drivers remain separated beyond the pooled three-sigma band in R275, the ruler is the cause and the answer-key re-pointing belongs to the operator.
NEXT=R275 both drivers in one session, order alternated, two processes each, same state and build, digests printed per process.
