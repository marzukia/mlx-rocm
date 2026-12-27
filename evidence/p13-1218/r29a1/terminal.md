# ROUND 29 terminal

Provenance: probe_md5=a3933dc6cfa1575ee58414039e683cb6; analyze_md5=6f442835bc256c2794e843e33124c525; wheel_so_md5=7f741814096164ab1883328c11882965; prompt_md5=ebcf931fa66a1a86b4c1e444d4fd968c. Configuration: full 32-layer depth, default pin, no cache-size override.
Machine time: start=10:57:18; done=10:57:37; seconds=19.
ARM T=978 status=OK prompt_tokens=978 prompt_sha256=959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da steady_n=4 median_ms=152.96357998158783 spread_ms=13.521838700398803 evictions=[0, 0, 0, 0, 0] stream_stable=True live_bytes_max=13042662792 wheel_so_md5=7f741814096164ab1883328c11882965.
ARM_WALLS T=978 steady_walls_ms=[159.96830584481359, 146.44646714441478, 148.89992098324, 157.02723897993565].
ARM T=489 status=OK prompt_tokens=489 prompt_sha256=b31155b701f8f49da43608c5fe61efa3a6ff101308d189e1bccda8d9dd6c8cbb steady_n=4 median_ms=287.6182475592941 spread_ms=7.198287872597575 evictions=[0, 0, 0, 0, 0] stream_stable=True live_bytes_max=6661471736 wheel_so_md5=7f741814096164ab1883328c11882965.
ARM_WALLS T=489 steady_walls_ms=[291.112903971225, 288.4229200426489, 286.8135750759393, 283.91461609862745].
ARM T=244 status=OK prompt_tokens=244 prompt_sha256=405b2ca1f6306e1048ed23b16f182a75865b93c4b51be0cd3458738129a91f52 steady_n=4 median_ms=58.544473024085164 spread_ms=1.7276210710406303 evictions=[0, 0, 0, 0, 0] stream_stable=True live_bytes_max=12871986616 wheel_so_md5=7f741814096164ab1883328c11882965.
ARM_WALLS T=244 steady_walls_ms=[59.99496509321034, 58.33099293522537, 58.75795311294496, 58.26734402216971].
ARM T=122 status=OK prompt_tokens=122 prompt_sha256=da1129044584696925531a71a032973f521440dff3af314b16621deb7718c7f7 steady_n=4 median_ms=50.74400000739843 spread_ms=1.395622966811061 evictions=[0, 0, 0, 0, 0] stream_stable=True live_bytes_max=12871986616 wheel_so_md5=7f741814096164ab1883328c11882965.
ARM_WALLS T=122 steady_walls_ms=[52.045444026589394, 50.64982105977833, 50.78355502337217, 50.70444499142468].
T978_REPRODUCTION: reference_ms=155.2205 scatter_ms=5.45 measured_ms=152.96357998158783 delta_ms=-2.25692001841216 pass=True.
FIT: status=INSTRUMENT_FINDING; c0_ms=-126.685029; c1_ms_per_token=1.270778426; c2_ms_per_token_squared=-0.001002127076; slope_se=0.178330312; relative_se=0.1403315546028889; control_pass=False; monotonic=False; wall_at_978_ms=157.617758; linear_share_at_978=7.8850335062886385; quadratic_share_at_978=-6.081285055002226; uncertainty_method=quadratic OLS on four steady arm medians; raw steady-wall residuals around that curve; dof=13.
READ: status=INSTRUMENT_FINDING; reads=['NON_MONOTONIC']; action=sampled in-model timer next.
INSTRUMENT ERROR: fit failed monotonicity or slope-uncertainty control.
No anchor percentage, PR, merge, or graded-gain claim is made by this terminal.
