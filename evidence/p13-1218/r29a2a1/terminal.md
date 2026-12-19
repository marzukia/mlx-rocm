# ROUND 29a2 terminal

Provenance: probe_md5=dbddeb6cebbe21f48c4902f3746f81f2; analyze_md5=54ae90aaedb9d612d1833705b69dd5d8; fit_lib_md5=6f442835bc256c2794e843e33124c525; wheel_so_md5=7f741814096164ab1883328c11882965; prompt_md5=ebcf931fa66a1a86b4c1e444d4fd968c. State label=cache-warm; default pin; one process.
Machine time: start=11:07:45; done=11:07:51; seconds=6.
ROUND_REP round=1 T=978 wall_ms=146.973304 evictions=0 active_before_bytes=12807102472 active_after_bytes=13051295184 peak_after_bytes=15508895224 cache_after_bytes=9458000 stream_sha=3cb65cad26f0a517 error=none.
ROUND_REP round=1 T=244 wall_ms=62.345505 evictions=0 active_before_bytes=12807102472 active_after_bytes=12865219912 peak_after_bytes=15508895224 cache_after_bytes=9932264 stream_sha=e888a676e1926d0c error=none.
ROUND_REP round=1 T=489 wall_ms=291.025398 evictions=0 active_before_bytes=12807102472 active_after_bytes=12920796504 peak_after_bytes=15508895224 cache_after_bytes=18319832 stream_sha=f615b071b8926fe8 error=none.
ROUND_REP round=1 T=122 wall_ms=50.668556 evictions=0 active_before_bytes=12807102472 active_after_bytes=12866286936 peak_after_bytes=15508895224 cache_after_bytes=8881360 stream_sha=46f9d22816179479 error=none.
ROUND_REP round=2 T=244 wall_ms=58.541452 evictions=0 active_before_bytes=12807102472 active_after_bytes=12866319704 peak_after_bytes=15508895224 cache_after_bytes=8848840 stream_sha=e888a676e1926d0c error=none.
ROUND_REP round=2 T=122 wall_ms=50.489219 evictions=0 active_before_bytes=12807102472 active_after_bytes=12870813080 peak_after_bytes=15508895224 cache_after_bytes=5930432 stream_sha=46f9d22816179479 error=none.
ROUND_REP round=2 T=978 wall_ms=153.003020 evictions=0 active_before_bytes=12807102472 active_after_bytes=12987436216 peak_after_bytes=15771612664 cache_after_bytes=73325160 stream_sha=3cb65cad26f0a517 error=none.
ROUND_REP round=2 T=489 wall_ms=290.437575 evictions=0 active_before_bytes=12807102472 active_after_bytes=12907863280 peak_after_bytes=15771612664 cache_after_bytes=30204472 stream_sha=f615b071b8926fe8 error=none.
ROUND_REP round=3 T=489 wall_ms=285.231830 evictions=0 active_before_bytes=12807102472 active_after_bytes=12907953400 peak_after_bytes=15771612664 cache_after_bytes=29959216 stream_sha=f615b071b8926fe8 error=none.
ROUND_REP round=3 T=978 wall_ms=163.740007 evictions=0 active_before_bytes=12807102472 active_after_bytes=12987436216 peak_after_bytes=15952262648 cache_after_bytes=73341544 stream_sha=3cb65cad26f0a517 error=none.
ROUND_REP round=3 T=122 wall_ms=50.471003 evictions=0 active_before_bytes=12807102472 active_after_bytes=12870831544 peak_after_bytes=15952262648 cache_after_bytes=5395880 stream_sha=46f9d22816179479 error=none.
ROUND_REP round=3 T=244 wall_ms=58.390027 evictions=0 active_before_bytes=12807102472 active_after_bytes=12866377048 peak_after_bytes=15952262648 cache_after_bytes=8783304 stream_sha=e888a676e1926d0c error=none.
AGGREGATE T=122 n=3 median_ms=50.48921913839877 spread_ms=0.19755307585000992 active_before_bytes=[12807102472, 12807102472, 12807102472] active_before_relative_range=0.0 state_diverged=False.
AGGREGATE T=244 n=3 median_ms=58.541452046483755 spread_ms=3.955477848649025 active_before_bytes=[12807102472, 12807102472, 12807102472] active_before_relative_range=0.0 state_diverged=False.
AGGREGATE T=489 n=3 median_ms=290.4375751968473 spread_ms=5.793567979708314 active_before_bytes=[12807102472, 12807102472, 12807102472] active_before_relative_range=0.0 state_diverged=False.
AGGREGATE T=978 n=3 median_ms=153.0030199792236 spread_ms=16.76670298911631 active_before_bytes=[12807102472, 12807102472, 12807102472] active_before_relative_range=0.0 state_diverged=False.
POSITION_TERM P_ms=1.7050260212272406; per_T={'122': -0.19755307585000992, '244': -3.955477848649025, '489': -5.793567979708314, '978': 16.76670298911631}; definition=mean(last-round wall minus first-round wall within each T).
T978_REPRODUCTION: reference_ms=155.2205 scatter_ms=5.45 measured_ms=153.0030199792236 delta_ms=-2.217480020776378 pass=True.
FIT_POOLED: c0_ms=-127.343156; c1=1.277464595; c2=-0.001006631900; relative_se=0.16696237799840388; control_pass=False; n=12; dof=9.
FIT_ROUND round=1: c0_ms=-129.344309; c1=1.301289659; c2=-0.001036888208; relative_se=0.48520857199843553; control_pass=False; n=4; dof=1.
FIT_ROUND round=2: c0_ms=-129.363873; c1=1.288801044; c2=-0.001017653632; relative_se=0.5042990644766819; control_pass=False; n=4; dof=1.
FIT_ROUND round=3: c0_ms=-123.321287; c1=1.242303082; c2=-0.000965353860; relative_se=0.5070151152920652; control_pass=False; n=4; dof=1.
READ: status=LENGTH_DEPENDENT_978_CLASSES_NEXT; reads=['WARM_JUMP_AT_489', 'NON_MONOTONIC_WARM_STATE']; action=price attention core and the 978-row output projection next.
No anchor percentage, PR, merge, or graded-gain claim is made by this terminal.
