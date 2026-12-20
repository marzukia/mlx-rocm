# COPES-CHECK 4172 addendum: R95 status and corrected ruling

STATUS: R95_STATUS_DEMOTED and SUPERSEDED by COPES-CHECK 4172. Attention is UN-PARKED. The original zero-card paper remains unchanged in this directory.

The former park rested on rates that fail the population test. The reference runs two contiguous attention classes per prefill request: grid_x 8192 at 3.5688 ms/pass and grid_x 7680 at 5.8305 ms/pass. The corrected reference prefill attention value is 9.3994 ms/pass. The honest rate pair is ours 5.33 TFLOP/s versus reference 20.01 TFLOP/s, a 3.76x gap. The ceiling is 38.2 - 9.4 = 28.8 ms/pass.

The 40 microsecond and 1.4 ms traffic bounds are STRUCK unless derived in a file. They answer a different question: a store, a workgroup-wide fence, and a scalar read-back per stage are dependency and synchronization costs, and neither number exists in the tree. The reference kernel reports LDS_Block_Size 0, so the register-resident candidate remains a real structural test.

The old 7.73/4.7 ms unpack figure is dead because it folds one cold pass into a 12-pass mean. Clean unpack is 3.5218 ms/pass on our side. The reference fuses dequant into its multiply, so its 60.7487 ms/pass already contains that cost. The honest matrix-side gap is 67.0127 + 3.5218 = 70.53 versus 60.75, or 9.78 ms/pass. The copy/staging gap 5.7143 ms/pass stands. The reference staging figure 3.0024 is not tracked; its own family cell is 0.0162 per rep. The 12.49 ms = 45 percent of the gate inventory is withdrawn.

R103 is the ordered register-resident attention test. Its result is R103_ATTENTION_BAR_NOT_MET, not a restoration of the park. The full correction record is evidence/p13-1218/r104-copes-4172/terminal.md and copes-4172-corrections.json.
