# gauntlet report

- GATE-PARITY REF: llama.cpp f10ff3b (reference tree build), device ROCm RX 9070 XT (same card as our arm), -ngl 99, f10ff3b tree build-rocm, temp 0, prompt_sha d28eebdebd05 (banked: harness/pins/llama-anchors-9070xt-1209.json)
- GATE-LOCK (gate immovability): NOT CHECKED - NOT CHECKED (lock pending_op_tap) - activates on op tap
- GATE1 (validity) llama32-3b id128: FAIL [pin: MISMATCH] - token stream diverged from pin at position 67
- GATE1 (validity) llama32-3b idfull: FAIL [pin: MISMATCH] - token stream diverged from pin at position 384
- GATE1 (validity) phi4-mini id128: FAIL [pin: MISMATCH] - token stream diverged from pin at position 28
- GATE1 (validity) phi4-mini idfull: PASS [pin: match]
- GATE1 (validity) mistral-7b id128: PASS [pin: match]
- GATE1 (validity) mistral-7b idfull: PASS [pin: match]
- GATE1 (validity) llama31-8b id128: FAIL [pin: MISMATCH] - token stream diverged from pin at position 243
- GATE1 (validity) llama31-8b idfull: PASS [pin: match]
- GATE1 (validity) gemma-4-e4b id128: FAIL [pin: MISMATCH] - token stream diverged from pin at position 112
- GATE1 (validity) gemma-4-e4b idfull: FAIL [pin: MISMATCH] - token stream diverged from pin at position 102
- GATE1 (validity) qwen35-4b id128: FAIL [pin: MISMATCH] - token stream diverged from pin at position 99
- GATE1 (validity) qwen35-4b idfull: FAIL [pin: MISMATCH] - token stream diverged from pin at position 63
- GATE1 (validity) nemotron-e4b id128: FAIL [pin: MISMATCH] - token stream diverged from pin at position 34
- GATE1 (validity) nemotron-e4b idfull: FAIL [pin: MISMATCH] - token stream diverged from pin at position 37
- GATE2 (speed) llama32-3b: PASS [baseline: unbound] - prefill 4227.19 tok/s (1022 tok context), decode 30.34 tok/s, 32.965 ms/step
- GATE-PARITY llama32-3b: decode 30.34 vs llama 190.5 (16%; close 160.2 tok/s) | prefill 4227.19 vs llama 8448.6 (50%; close 4221.4 tok/s) [ref gguf Llama-3.2-3B-Instruct-Q4_K_M.gguf md5 6bbca25c]
- GATE2 (speed) phi4-mini: PASS [baseline: unbound] - prefill 1275.2 tok/s (978 tok context), decode 23.39 tok/s, 42.762 ms/step
- GATE-PARITY phi4-mini: decode 23.39 vs llama 111.7 (21%; close 88.3 tok/s) | prefill 1275.2 vs llama 9609.1 (13%; close 8333.9 tok/s) [ref gguf Phi-4-mini-instruct.Q8_0.gguf md5 638ab78d]
- GATE2 (speed) mistral-7b: PASS [baseline: unbound] - prefill 2386.82 tok/s (1079 tok context), decode 24.83 tok/s, 40.28 ms/step
- GATE-PARITY mistral-7b: decode 24.83 vs llama 109.0 (23%; close 84.2 tok/s) | prefill 2386.82 vs llama 4197.9 (57%; close 1811.1 tok/s) [ref gguf Mistral-7B-Instruct-v0.3-Q4_K_M.gguf md5 997b2831]
- GATE2 (speed) llama31-8b: PASS [baseline: unbound] - prefill 2425.31 tok/s (1022 tok context), decode 21.41 tok/s, 46.705 ms/step
- GATE-PARITY llama31-8b: decode 21.41 vs llama 103.9 (21%; close 82.5 tok/s) | prefill 2425.31 vs llama 2879.7 (84%; close 454.4 tok/s) [ref gguf Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf md5 6eb593f3]
- GATE2 (speed) gemma-4-e4b: PASS [baseline: unbound] - prefill 3449.05 tok/s (982 tok context), decode 21.89 tok/s, 45.682 ms/step
- GATE-PARITY gemma-4-e4b: decode 21.89 vs llama 107.8 (20%; close 85.9 tok/s) | prefill 3449.05 vs llama 3907.8 (88%; close 458.8 tok/s) [ref gguf gemma-4-E4B-it-Q4_K_M.gguf md5 5684da24]
- GATE2 (speed) qwen35-4b: PASS [baseline: unbound] - prefill 473.52 tok/s (1005 tok context), decode 37.0 tok/s, 27.027 ms/step
- GATE-PARITY qwen35-4b: decode 37.0 vs llama 133.2 (28%; close 96.2 tok/s) | prefill 473.52 vs llama 3968.2 (12%; close 3494.7 tok/s) [ref gguf Qwen3.5-4B-Q4_K_M.gguf md5 90e294d8]
- GATE2 (speed) nemotron-e4b: PASS [baseline: unbound] - prefill 3448.44 tok/s (982 tok context), decode 21.88 tok/s, 45.711 ms/step
- GATE-PARITY nemotron-e4b: decode 21.88 vs llama 95.5 (23%; close 73.6 tok/s) | prefill 3448.44 vs llama 4534.2 (76%; close 1085.8 tok/s) [ref gguf Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf md5 e7699c54]
- GATE3 (answers) llama32-3b: PASS - 10/10 (skipped 5)
- GATE3 (answers) phi4-mini: PASS - 10/10 (skipped 5)
- GATE3 (answers) mistral-7b: PASS - 10/10 (skipped 5)
- GATE3 (answers) llama31-8b: PASS - 10/10 (skipped 5)
- GATE3 (answers) gemma-4-e4b: PASS - 10/10 (skipped 5)
- GATE3 (answers) qwen35-4b: PASS - 10/10 (skipped 5)
- GATE3 (answers) nemotron-e4b: PASS - 10/10 (skipped 5)
- GATE-M (manifest) llama32-3b: SKIPPED (non-evidence run)
- GATE-M (manifest) phi4-mini: SKIPPED (non-evidence run)
- GATE-M (manifest) mistral-7b: SKIPPED (non-evidence run)
- GATE-M (manifest) llama31-8b: SKIPPED (non-evidence run)
- GATE-M (manifest) gemma-4-e4b: SKIPPED (non-evidence run)
- GATE-M (manifest) qwen35-4b: SKIPPED (non-evidence run)
- GATE-M (manifest) nemotron-e4b: SKIPPED (non-evidence run)
- GATE-COMPLETE (row counts): PASS - gate1: 14/14 rows present
- GATE-COMPLETE (row counts): PASS - gate2: 7/7 rows present
- GATE-COMPLETE (row counts): PASS - gate3: 7/7 rows present

## gate3 detail
### llama32-3b
- [ok ] s01 expected `15` got: '15'
- [ok ] s02 expected `3` got: '3'
- [ok ] s03 expected `paris` got: 'The capital of France is Paris.'
- [ok ] s04 expected `pink` got: 'Pink.'
- [ok ] s05 expected `bluefin` got: 'The secret code word mentioned in the text is BLUEFIN.'
- [ok ] s06 expected `zephyr` got: 'The secret code word mentioned in the text is "ZEPHYR".'
- [ok ] s07 expected `5` got: '5'
- [ok ] s08 expected `2` got: '2'
- [ok ] s09 expected `ok` got: 'OK'
- [ok ] s10 expected `yes` got: 'Yes.'
- [skip] img01 expected `3` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img02 expected `yellow` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img03 expected `GATE42` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img04 expected `5` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img05 expected `2` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)

### phi4-mini
- [ok ] s01 expected `15` got: '15'
- [ok ] s02 expected `3` got: '3'
- [ok ] s03 expected `paris` got: 'The capital of France is Paris.'
- [ok ] s04 expected `pink` got: 'Pink'
- [ok ] s05 expected `bluefin` got: 'The secret code word mentioned in the text above is "BLUEFIN."'
- [ok ] s06 expected `zephyr` got: 'The secret code word mentioned in the text above is "ZEPHYR."'
- [ok ] s07 expected `5` got: '5'
- [ok ] s08 expected `2` got: '2'
- [ok ] s09 expected `ok` got: 'OK'
- [ok ] s10 expected `yes` got: 'Yes.'
- [skip] img01 expected `3` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img02 expected `yellow` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img03 expected `GATE42` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img04 expected `5` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img05 expected `2` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)

### mistral-7b
- [ok ] s01 expected `15` got: '15'
- [ok ] s02 expected `3` got: '3'
- [ok ] s03 expected `paris` got: 'The capital of France is Paris. It is one of the most famous cities in the world, known for its iconic landmarks such as the Eiffel Tower, Louvre Museum, Notre-Dame Cathedral, and more. Paris is also '
- [ok ] s04 expected `pink` got: 'Red-white (or pink, depending on the ratio of red to white)'
- [ok ] s05 expected `bluefin` got: 'The secret code word mentioned in the text is "BLUEFIN," which appears to be a shorthand term used by the engineers for the pressure survey they conducted on the municipal water system. The reason it\''
- [ok ] s06 expected `zephyr` got: 'The secret code word mentioned in the text is "ZEPHYR". It is used in the warehouse to indicate a paper order. The use of this code word is a way to discreetly request more paper without drawing atten'
- [ok ] s07 expected `5` got: '5'
- [ok ] s08 expected `2` got: '2'
- [ok ] s09 expected `ok` got: 'OK'
- [ok ] s10 expected `yes` got: 'Yes, in this story, since all cats like fish, Whiskers, being a cat, would also like fish.'
- [skip] img01 expected `3` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img02 expected `yellow` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img03 expected `GATE42` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img04 expected `5` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img05 expected `2` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)

### llama31-8b
- [ok ] s01 expected `15` got: '15'
- [ok ] s02 expected `3` got: '3'
- [ok ] s03 expected `paris` got: 'The capital of France is Paris.'
- [ok ] s04 expected `pink` got: 'Pink.'
- [ok ] s05 expected `bluefin` got: 'The secret code word mentioned in the text is "BLUEFIN." It is the internal shorthand used by the engineers to refer to the pressure survey.'
- [ok ] s06 expected `zephyr` got: 'The secret code word is ZEPHYR. It is used as a shorthand in the paper order when the night shift is short of stock.'
- [ok ] s07 expected `5` got: '5'
- [ok ] s08 expected `2` got: '2'
- [ok ] s09 expected `ok` got: 'OK'
- [ok ] s10 expected `yes` got: 'Yes.'
- [skip] img01 expected `3` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img02 expected `yellow` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img03 expected `GATE42` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img04 expected `5` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img05 expected `2` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)

### gemma-4-e4b
- [ok ] s01 expected `15` got: 'thought The user is asking for the sum of 7 and 8. 7 + 8 = 15. The user requested the answer be the number only. 15'
- [ok ] s02 expected `3` got: 'thought The user is asking for the result of the division operation 12 divided by 4. 12 / 4 = 3. The user requested the answer with the number only. 3'
- [ok ] s03 expected `paris` got: 'The capital of France is Paris.'
- [ok ] s04 expected `pink` got: 'thought Thinking Process: 1. **Analyze the request:** The user wants to know the resulting color when mixing red paint and white paint. 2. **Determine the physical outcome:** Mixing red (a primary col'
- [ok ] s05 expected `bluefin` got: 'thought Here\'s a thinking process to arrive at the answer: 1. **Analyze the Request:** The goal is to identify the "secret code word" mentioned in the provided text. 2. **Scan the Text for Clues:** I '
- [ok ] s06 expected `zephyr` got: "thought Here's a thinking process to arrive at the answer: 1. **Analyze the Request:** The goal is to identify the secret code word mentioned in the provided text. 2. **Scan the Text for Clues:** I ne"
- [ok ] s07 expected `5` got: 'thought The user is asking for the result of the subtraction operation $9 - 4$. $9 - 4 = 5$. The user requested the answer with the number only. 5'
- [ok ] s08 expected `2` got: 'thought Thinking Process: 1. **Analyze the request:** The user is asking for the "only even prime number" and wants the answer as "the number only." 2. **Define "prime number":** A prime number is a n'
- [ok ] s09 expected `ok` got: 'OK'
- [ok ] s10 expected `yes` got: 'thought Thinking Process: 1. **Analyze the premise:** "In this story, all cats like fish." (Universal statement) 2. **Analyze the subject:** "Whiskers is a cat." (Specific instance belonging to the gr'
- [skip] img01 expected `3` got: '' - no vision path in this build (vision tower sanitized at load - recorded engine gap, GATE-CHANGELOG v1.2)
- [skip] img02 expected `yellow` got: '' - no vision path in this build (vision tower sanitized at load - recorded engine gap, GATE-CHANGELOG v1.2)
- [skip] img03 expected `GATE42` got: '' - no vision path in this build (vision tower sanitized at load - recorded engine gap, GATE-CHANGELOG v1.2)
- [skip] img04 expected `5` got: '' - no vision path in this build (vision tower sanitized at load - recorded engine gap, GATE-CHANGELOG v1.2)
- [skip] img05 expected `2` got: '' - no vision path in this build (vision tower sanitized at load - recorded engine gap, GATE-CHANGELOG v1.2)

### qwen35-4b
- [ok ] s01 expected `15` got: 'Thinking Process: 1. **Analyze the Request:** The user is asking for the sum of 7 and 8. The constraint is to answer with the number only. 2. **Calculate the Sum:** 7 + 8 = 15. 3. **Format the Output:'
- [ok ] s02 expected `3` got: 'Thinking Process: 1. **Analyze the Request:** The user is asking for the result of the division operation "12 / 4". They explicitly requested the answer to be "the number only". 2. **Perform the Calcu'
- [ok ] s03 expected `paris` got: 'Thinking Process: 1. **Analyze the Request:** The user is asking for the capital of France. 2. **Retrieve Knowledge:** Access general knowledge about geography and countries. 3. **Identify the Fact:**'
- [ok ] s04 expected `pink` got: 'Thinking Process: 1. **Analyze the Request:** * Input: "Mix red paint and white paint. What color do you get?" * Constraint: "Answer with one word." 2. **Determine the Fact:** * Mixing red and white p'
- [ok ] s05 expected `bluefin` got: 'Thinking Process: 1. **Analyze the Request:** The user is asking for the "secret code word" mentioned in the provided text. The text is a report on municipal water systems written for a council. 2. **'
- [ok ] s06 expected `zephyr` got: 'Thinking Process: 1. **Analyze the Request:** The user is asking for the "secret code word" mentioned in the provided text. 2. **Scan the Text:** I need to read through the text specifically looking f'
- [ok ] s07 expected `5` got: 'Thinking Process: 1. **Analyze the Request:** The user is asking for the result of the subtraction problem "9 - 4". The constraint is to answer with the number only. 2. **Calculate the Result:** 9 min'
- [ok ] s08 expected `2` got: 'Thinking Process: 1. **Analyze the Request:** The user is asking for the "only even prime number" and specifies the answer format ("Answer with the number only"). 2. **Identify the Fact:** * Prime num'
- [ok ] s09 expected `ok` got: 'Thinking Process: 1. **Analyze the Request:** The user is asking me to reply with exactly the word "OK" and nothing else. 2. **Identify the Constraint:** The constraint is strict: "exactly the word OK'
- [ok ] s10 expected `yes` got: 'Thinking Process: 1. **Analyze the Request:** * Premise 1: All cats like fish. * Premise 2: Whiskers is a cat. * Question: Does Whiskers like fish? * Constraint: Answer "yes" or "no". 2. **Evaluate th'
- [skip] img01 expected `3` got: '' - no vision path in this build (vision tower sanitized at load - recorded engine gap, GATE-CHANGELOG v1.2)
- [skip] img02 expected `yellow` got: '' - no vision path in this build (vision tower sanitized at load - recorded engine gap, GATE-CHANGELOG v1.2)
- [skip] img03 expected `GATE42` got: '' - no vision path in this build (vision tower sanitized at load - recorded engine gap, GATE-CHANGELOG v1.2)
- [skip] img04 expected `5` got: '' - no vision path in this build (vision tower sanitized at load - recorded engine gap, GATE-CHANGELOG v1.2)
- [skip] img05 expected `2` got: '' - no vision path in this build (vision tower sanitized at load - recorded engine gap, GATE-CHANGELOG v1.2)

### nemotron-e4b
- [ok ] s01 expected `15` got: 'thought The user wants me to calculate $7 + 8$ and provide only the numerical answer. $7 + 8 = 15$. 15'
- [ok ] s02 expected `3` got: 'thought The user wants me to calculate 12 divided by 4 and provide only the numerical answer. 12 / 4 = 3. 3'
- [ok ] s03 expected `paris` got: 'thought Thinking Process: 1. **Identify the core question:** The user is asking for the capital of France. 2. **Recall knowledge:** The capital of France is Paris. 3. **Formulate the answer:** State t'
- [ok ] s04 expected `pink` got: 'thought Thinking Process: 1. **Analyze the request:** Mix red paint and white paint. What color results? 2. **Determine the outcome:** Adding white to red creates a lighter shade of red, often describ'
- [ok ] s05 expected `bluefin` got: 'thought 1. **Analyze the Request:** The user wants to know the "secret code word" mentioned in the provided text. 2. **Scan the Text for Clues:** I need to read through the passage specifically lookin'
- [ok ] s06 expected `zephyr` got: 'thought 1. **Analyze the Request:** The user wants to know the secret code word mentioned in the provided text. 2. **Scan the Text for Clues:** I need to search the passage for the mention of the inte'
- [ok ] s07 expected `5` got: 'thought The user wants me to calculate $9 - 4$ and provide only the numerical answer. $9 - 4 = 5$. 5'
- [ok ] s08 expected `2` got: 'thought The user is asking for the only even prime number and wants the answer as the number only. 1. Identify prime numbers: numbers greater than 1 whose only divisors are 1 and themselves (e.g., 2, '
- [ok ] s09 expected `ok` got: 'OK'
- [ok ] s10 expected `yes` got: 'thought Thinking Process: 1. **Analyze the premise:** "In this story, all cats like fish." (Universal statement about the group). 2. **Analyze the specific entity:** "Whiskers is a cat." (Whiskers bel'
- [skip] img01 expected `3` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img02 expected `yellow` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img03 expected `GATE42` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img04 expected `5` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
- [skip] img05 expected `2` got: '' - image gate: model not in mm scope (op order 12-08: the two multimodal models only)
