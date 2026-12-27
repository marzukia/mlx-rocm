# R178 bound arithmetic

DRIVER_MD5=08942605c9836af948566aa2f9deb02e LAUNCHER_MD5=1c6aad5eb647c23aa929c61d10c0f292 BRANCH_TIP_EQUALITY=PASS

BASELINE exact_row_sum_ms=89.821974; cloudy_published_rounded_ms=89.8212; rounding_difference_ms=0.000773999999992725

WEIGHT_ONLY packed_weight_bytes_per_pass=10810942464.0; pooled_qmv_weight_GB_per_s=488.20722497296583; projected_ms_per_pass=22.144167294121157; formula=(bytes_per_pass/GB_per_s)/1e9*1000

CURRENT_FULL_WEIGHT_AT_PACKED_RATE current_full_weight_bytes_per_pass=17637820416.0; projected_ms_per_pass=36.12773329394436; label=COUNTERFACTUAL_RATE_CONVERSION_NOT_A_MEASURED_SAVING

LOGICAL logical_bytes_per_pass=27900987994.0; pooled_qmv_logical_GB_per_s=1495.4028067180352; projected_ms_per_pass_at_qmv_logical_rate=18.657841130601046; projected_ms_per_pass_at_weight_rate=57.14988752070394

GRADED_RULER rescale_factor=0.6536 baseline_equivalent_ms=58.70713632; weight_projection_equivalent_ms=14.473427743437588; logical_projection_equivalent_ms=12.194764962960843

ASSUMPTION Packed q8 weights plus per-output-column BF16 activation, BF16 scales+biases, and BF16 output for every matrix launch. The logical-rate column assumes L2 reuse; the weight-rate column holds bandwidth at the measured packed-weight rate. The lm_head uses the pooled qmv rate as a no-bias proxy.

PACKED_ABOVE_DECODE=NOT_AVAILABLE for the tracked affine q8 prefill dispatch; source-capable but unselected kernels remain listed in DISPATCH-LIST.csv.

LABEL=BOUND_NOT_A_MEASURED_SAVING; WIN_CLAIM=NONE; decode=FROZEN; build=NOT_RUN; card=NONE
