# R72 G4 wall terminal

STATUS: G4_WALL_GATE_PASS. Session 2026-12-20T06:29:11Z to 06:30:30Z, elapsed 79 s against the 420 s cap. `wall_scored=true`.

- Pre-flight: 12 resolved commands and six `DRY_RUN_OK` allocations completed before launch; requested and actual allocation bytes were 117440512 B. Analyzer MD5 `c1784f27b433f345083e98ef59adeaf8`; probe MD5 `c4bdaf076961e64d3c359eaa7e611f37`.
- Wheels: board `7f741814096164ab1883328c11882965` at `0.32.3.dev20261219+6312ad6c`; candidate `6552c32444b5a7a4edced958511af1e9` at `0.32.3.dev20261220+8f686719`.
- Phi4-mini: board median 206.5799388801679 ms, spread 11.139336973428726 ms; candidate median 205.04291506949812 ms, spread 9.631883003748953 ms. Paired delta -1.5370238106697798 ms, absolute delta 1.5370238106697798 ms, inside the 5.45 ms band. Candidate bars: minimum 127.22315305283531 ms, gap +77.8197620166628 ms, `DOES-NOT-MEET_MINIMUM`; reference 101.77852244226825 ms, gap +103.26439262722987 ms, `DOES-NOT-BEAT`. Board gaps are +79.35678582733259 ms and +104.80141643789965 ms with the same verdicts.
- Mistral: board median 310.52905647084117 ms, spread 30.817257473245263 ms, failed processes 1/2 and failed reps 0/20 attempted; candidate median 275.189628591761 ms, spread 2.626416622661054 ms, failed processes 0/2 and failed reps 0/20. Candidate bars: minimum 321.29159818004246 ms, gap -46.10196958828146 ms, `MEETS_MINIMUM`; reference 257.033278544034 ms, gap +18.156350047727017 ms, `DOES-NOT-BEAT`. Board gaps are -10.762541709201287 ms and +53.49577792680719 ms; board reference verdict is `DOES-NOT-BEAT`.
- Llama31: board median 283.1101395422593 ms, spread 11.194856837391853 ms, failed processes 1/2 and failed reps 1/16 attempted; candidate median 258.3918650634587 ms, spread 7.553112111054361 ms, failed processes 0/2 and failed reps 0/20. Candidate bars: minimum 443.6225995763448 ms, gap -185.2307345128861 ms, `MEETS_MINIMUM`; reference 354.8980796610758 ms, gap -96.50621459761715 ms, `BEATS`. Board gaps are -160.5124600340855 ms and -71.78794011881655 ms; board reference verdict is `BEATS`.
- Per-arm rc: mistral board `[0, 2]`, candidate `[0, 0]`; llama31 board `[2, 0]`, candidate `[0, 0]`; phi4-mini board and candidate `[0, 0]`.
- Identity: mistral has one complete value pair and `NO_BOARD_BASELINE` at process 2, with no value mismatches. Llama31 and phi4-mini each have two complete pairs and no mismatches. All 12 measured payloads omit the `counter_offsets` key.

No percentages, PR before Cloudy PR prep, merge, answer-key change, decode, vLLM touch, or sixth attention build.
