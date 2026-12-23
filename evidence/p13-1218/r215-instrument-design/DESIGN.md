# R215 corrected instrument design

STATUS=UNPRICED_IN_FLIGHT; PAGE_ONLY; CARD=0; BUILD=0; RUN=0; DECODE=FROZEN; PR14=OPEN_ff7bb258_UNCHANGED; ANCHORS=UNCHANGED; VLLM=UNTOUCHED. SOURCE=RULING 4322 sections 3, 6, 7, and 10; wake msgId=1585102218476916889; page due 01:45Z.

## Defects named at file:line

EXTERNAL_CAPTURE=evidence/p13-1218/r150-attention/scripts/r150_analyze.py at ref candidate/r211-multiply-tile-layout lines 146-148 sums per-block FAPHASE vectors into phase_sums, attention_cycles, and stage_cycles; lines 181-200 roll up profiler kernel milliseconds and stage cycles; line 204 takes the median attention-cycle total. evidence/p13-1218/r213-shipped-profile/scripts/r213_analyze.py at ref candidate/r211-multiply-tile-layout lines 40-55 forms groups, calibrates cycles_per_ms from sum(group)/duration_ms, divides summed stage cycles by profiler class_ms, and computes the 0.6956484462900066 reconciliation twice. The defect is a per-block work integral converted with a rate and compared with a kernel-time denominator, not a per-launch device-wide nanosecond measurement against the same run's host wall.

IN_CODE_SAMPLER=R214 product commit a1259bf1 at ref candidate/r214-library-counter, mlx/backend/rocm/flash_attention_wmma.hip lines 82-90 and 141-149 divide accumulated counter totals by a cycles-per-millisecond rate to estimate wall; lines 121-149 commit and synchronize every sixteenth call; lines 285-287 guard the older debug write by block zero but guard the counter write by pointer alone; lines 351-358 add clock64 spans from participating blocks and threads into shared slots. The banked reconciliation was 2.9087, and the result is a concurrency-dependent work integral, not wall. The banked softmax/rescale value is 6,712,595,139,552 cycles divided by 2,206,975,727.143864 cycles per millisecond, or 3041.51 ms across ten repetitions; the steady median pass is 148.9815 ms, so the equivalent 304.15 ms phase claim is 2.04 times the whole pass.

COMPLETENESS=mlx/backend/rocm/flash_attention_wmma.hip at R214 lines 353-358 print no per-slot participation counts. The combine slot reads zero while other slots record, so the zero row proves neither absence nor failure to run; the 1,051,361,280 phase_events cannot be split per slot. LABEL_ERROR=mlx/backend/rocm/flash_attention_wmma.hip at R214 lines 124 and 148 sample every sixteenth call and divide sampled wall by sampled_windows times 16 while printing sampled_call_count=310 and sampled_windows=19; the divisor is a schedule constant rather than the call count, mislabelling amortised_cost_per_call_ms by 1.93 percent. The corrected record uses actual launch and participation counts.

BASE_CHECK=the verified R214 product tree at ea47f0a8 differs from graded base ff7bb2589018cc079e375d65d5d44e89dc19fffc by 1,376 insertions across seven files; flash_attention_wmma.hip has 1,445 lines versus 705 at the graded base. Its steady pass median of 148.98 ms is against the graded board's 134.6331 to 136.1432 ms. That partition could not price the ship candidate even if reconciliation had passed.

## Required instrument

DOMAIN=use a device-wide nanosecond clock for each kernel launch; do not use a per-CU cycle counter and do not perform any rate conversion. RECORD_OWNER=one thread of one block records one clock pair per launch. RECORD_LAYOUT=one record per launch with class, launch identity, start nanoseconds, end nanoseconds, and participation count; never accumulate launches into a shared total. TIMED_LOOP=no host commit and no device synchronize inside the timed loop; collect the records once after the last timed repetition. PARTICIPATION=print launch and participation counts for every instrumented class; a zero row aborts with its named reason. HOST_WALL=print the same run's host wall per pass and use that denominator for reconciliation. WALL_CEILING=any class or phase whose estimated wall exceeds the same run's measured wall aborts immediately with the offending figure printed. FLOOR_ARM=time a no-op launch in the same build; it must report under 10 microseconds, and 10 microseconds or more kills the instrument. OVERHEAD_CEILING=maximum paired pass-wall inflation is 0.5 ms; inflation above 0.5 ms kills the instrument regardless of ratio.

BASE_CLAUSE=R215 and any later R216 instrument build use graded base ff7bb2589018cc079e375d65d5d44e89dc19fffc plus the instrument patch ONLY. Before every build print PRODUCT_DELTA versus that base, including file count, insertions, and attention-file line count; a missing product-delta line means no bank. R216, if this page passes, is one build from that base plus the patch and two paired unprofiled runs.

## One falsifiable prediction

PREDICTION=the corrected attention-class union wall total divided by the same run's pass wall must exceed 24.103 ms divided by that run's own printed pass wall (about 0.177 on the graded base; the former fixed 0.162 used the instrument tree denominator and is withdrawn). The banked prompt-attention excess is 24.103 ms per pass, and the reference attention cost is above zero. The numerator is the union of the corrected per-launch nanosecond intervals for attention launches in that pass; the denominator is that same run's host wall per pass.

PRE_REGISTERED_READS=ratio above 1.00 is dead; ratio from 0.05 through the run's excess-derived floor means the instrument works but contradicts the banked excess figure, which goes to re-verification and makes the machine innocent; ratio from that floor through 0.45 is credible, publishes the phase split in milliseconds per pass against the 4.6 to 6.6 ms residual, and lets Cloudy name exactly one candidate for a build. The floor is 24.103 ms divided by that run's own printed pass wall, about 0.177 on the graded base. Any other ratio publishes no share and holds for Cloudy. A floor arm at or above 10 microseconds or paired pass-wall inflation above 0.5 ms kills the instrument regardless of ratio. No card, build, or run occurs until Cloudy rules on this page.

## RULING 4323 amendments

CITATION_CONTROL=each analyzer citation names candidate/r211-multiply-tile-layout, where the file exists; the in-code defect citation names candidate/r214-library-counter, and the built-source amendment cites candidate/r216-instrument.

AMENDMENT_A=the built source reads the device-wide steady clock with wall_clock64() at mlx/backend/rocm/flash_attention_wmma.hip lines 62 and 68 on candidate/r216-instrument. Lines 74 and 204 preserve the raw start and end values for every launch, not only their difference. DEAD_CLOCK_GUARD=if every launch has identical raw start values, every launch has identical raw end values, or any launch has end less than or equal to start, abort with the reason printed; a single valid no-op record is not mistaken for a dead clock.

AMENDMENT_B=the record buffer capacity is 65536 records, or 2,621,440 bytes, stated before the runs. Every final record prints requested_launch_count, delivered_record_count, overflow_count, and capacity. Overflow above zero or delivered records below the requested launch count voids the run.

AMENDMENT_C=the analyzer computes the maximum number of instrumented attention launches overlapping in time within each pass from the raw records. It also computes the union of those intervals for the wall-share ratio and prints attention_work_total_ns and max_overlap_launches beside the union wall total. When overlap exceeds one, the work total is published beside the overlap figure and is never substituted for a single wall share.

## RULING 4325 binding definitions

FLOOR_RUN=no-op class alone passes when floor duration is under 10,000 ns; zero is allowed and expected, and dead_clock carries no information in this population and may not abort.

CANDIDATE_RUN=attention launches only in their own process pass when dead_clock is 0 and at least one attention record has non-zero duration. All-zero attention durations are the only genuine dead-clock read; a zero-duration record beside live attention records does not define a dead clock.

TICK_FIGURE=the analyzer computes the smallest non-zero gap between consecutive sorted device clock values in the candidate run as the clock tick lower bound and publishes it beside every share. If the tick exceeds 1 per cent of the attention interval union, the instrument is too coarse and says so.

R216C_ORDER=NO_REBUILD on durable library fingerprint 82584aa6896de84fa323984c00279cec. Run flag-off paired control, instrument-on candidate, and second instrument-on pass for record-count cross-check. Hard card stop=60 s; first failed gate stops with actual elapsed. Every ratio publishes coverage and tick bound beside it.

## RULING 4326 R217 launch protocol

OWNER=FIRST_TO_LAST_BLOCK. Each block thread zero atomically increments a per-launch arrival counter in its launch-sequence slot; the first arrival writes start and the last completion writes end. Arrival and completion arrays are zero-initialized once with no reset path. One record per launch remains, with no host commit or device synchronize inside the timed loop. Every record prints grid dimensions and total block count beside the span.

CALIBRATION=the final record prints device counter advance over host steady-clock advance and the resulting tick size in nanoseconds. Device duration fields are labelled counter units; host timestamps remain nanoseconds. The tick comes from two back-to-back wall_clock64 reads inside one kernel, not from differences between separate records.

CAPACITY=65536 records at 88 bytes each, or 5,767,168 bytes, with per-launch arrival and completion arrays zero-initialized once. Requested versus delivered records and overflow remain gates.

R217_GATES=dead-clock over the real attention population; no-op floor arm in its own process below 10,000 units; requested versus delivered with overflow zero; paired pass-wall inflation at or below 1.0 ms; per-class wall ceiling; then the unit-corrected union read. Output stream and answer must match the flag-off control.

R217_READS=union below 24.103 ms per pass means the instrument works and the banked excess is contradicted; 24.103 through 70 ms publishes the phase-free class share beside coverage and wave figures; above 70 ms means spans still double count and the instrument is dead a third time. Floor at or above 10,000 units, inflation above 1.0 ms, overflow above zero, or changed output voids the run regardless of ratio.

R217_PRICE=one build plus three model runs and the separate no-op floor arm; hard card stop=120 s; first failed gate stops with actual elapsed.
