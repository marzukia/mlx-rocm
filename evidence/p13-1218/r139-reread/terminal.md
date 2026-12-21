STATUS: R139_ROW_PROFILE_COMPLETE; WALL_COMMAND_COMPLETE; WALL_GATE_FAIL; LEVER_DIES_OUTRIGHT.
PROVENANCE: wheel_md5=e91103079fb250d037b8374f313ea9e0; wheel_source_head=890a863b55f08405fe02c1dbb5d37ad337d7edf6; build=false.
COMMANDS: r139_row_profile.py <HOME>/r138-sweep <HOME>/r139-row-profile e91103079fb250d037b8374f313ea9e0; r139_wall_session.sh; r139_wall_analyze.py <HOME>/r139-wall/results <HOME>/r139-wall/analysis e91103079fb250d037b8374f313ea9e0. Raw outputs are in row-profile/, walls/raw/, walls/logs/, walls/results/, and walls/analysis/.
ROW_PROFILE: overall_read=INDEX_DEPENDENT_STEP_REMAINS; rows_below_32_differing_entries=0 in every case; 22 raw arrays banked. Full per-band metrics are in row-profile/<case>.json.
WALL_S1: control_median_ms=151.38870803639293; candidate_median_ms=153.8537358865142; delta_ms=-2.4650278501212597; bar_met=false; accepted_set_range_pass=false; reference_scatter_context=true; shipping_delta_ms=0.25095803639291603.
WALL_S2: control_median_ms=145.6500617787242; candidate_median_ms=154.9623250029981; delta_ms=-9.31226322427392; bar_met=false; accepted_set_range_pass=false; reference_scatter_context=false; shipping_delta_ms=-5.487688221275818.
SUMMARY: bar_met_both=false; accepted_set_range_pass_both=false; wall_gate_pass=false; lever_dies_outright=true.
ATTEMPT_RECORD: the first wall wrapper returned rc=127 because r139-run.sh was missing after transfer. The script was copied and the paired sessions reran successfully in 24 s; walls/session.log preserves both attempts.
PRIMARY_EVIDENCE: row-profile/summary.json, walls/analysis/summary.json, walls/session.env, session.env.
