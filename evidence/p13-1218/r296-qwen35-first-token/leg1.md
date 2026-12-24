# R296 leg 1 — qwen35-4b first-token analysis

STATUS=LEG1_COMPLETE; MODEL_EXECUTION=NONE; BUILD=NONE; GPU_CARD_SECONDS=0; LEG2=NOT_LAUNCHED.

## Template and loader

- `harness/run.py:160-168` loads the model and tokenizer from the resolved model directory; `harness/run.py:188-195` calls `tokenizer.apply_chat_template` with `add_generation_prompt=True` and no `enable_thinking` argument.
- `mlx_lm/utils.py:699-701` calls `load_tokenizer` for that directory; `mlx_lm/tokenizer_utils.py:719-721` constructs `AutoTokenizer.from_pretrained(model_path, ...)`.
- `mlx_lm/tokenizer_utils.py:391-404` is the effective wrapper path. When the caller does not supply the thinking keyword, lines 394-395 inject `enable_thinking=self.has_thinking`; lines 449-451 define `has_thinking` from the inferred thinking markers. The vocabulary inference is at lines 265-280.
- `models/Qwen3.5-4B-4bit/chat_template.jinja:147-153` is the selected checkpoint template. Its `add_generation_prompt` branch emits `<|im_start|>assistant\n`, then emits `<think>\n` when `enable_thinking` is not false; the false branch emits `<think>\n\n</think>\n\n`.
- Direct wrapper inspection printed `has_thinking=True`, `thinking_kwarg=enable_thinking`, and `has_chat_template=True`. The wrapped 1005-token prompt ends in `<|im_start|>assistant\n<think>\n`.

## Generation settings

- `harness/run.py:252-257` calls `generate_step(out, model, max_tokens=gen_tokens)` without a sampler or sampling settings. The installed `mlx_lm/generate.py:314-325` declares `sampler=None`, and line 394 selects `greedy_sampler` when no sampler is supplied.
- The model directory has no `generation_config.json`. Its `config.json` `text_config` has no `do_sample`, `temperature`, or `enable_thinking` field; the relevant present fields are `eos_token_id=248044` and `use_cache=true`.
- Thus the answer leg is greedy decoding with the wrapper-selected thinking template, not a sampling-temperature choice.

## Decoded first eight tokens

- Stored answer `[8160, 579, 264, 7047, 1817, 421, 11177, 310]` decodes to `Here's a thinking process that leads to`; token zero is `Here`.
- Current output `[90700, 8340, 25, 271, 16, 13, 220, 2972]` decodes to `Thinking Process:\n\n1.  **`; token zero is `Thinking`.

## Prediction

PREDICTION, NOT A MEASURED RESULT: passing `enable_thinking=False` at `harness/run.py:190-194` will suppress the wrapper default at `mlx_lm/tokenizer_utils.py:394-395`, select the closed-thinking branch at `chat_template.jinja:149-150`, and move the first generated token from `90700` (`Thinking`) toward `8160` (`Here`).

The CPU render of that disabled setting produces 1007 prompt tokens, not the fixed 1005-token leg 2 prompt. The prediction therefore identifies a site; it is not a same-prompt controlled result. Leg 2 remains the reference-engine datum ordered by Cloudy.
