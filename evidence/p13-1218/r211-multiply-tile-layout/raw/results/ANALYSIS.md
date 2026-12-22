# R211 cold-excluded analysis

STATUS=COMPLETE; ACCURACY_PASS=true; MEMORY_PARITY_PASS=true; BASIS=COLD_EXCLUDED_REPS_1_THROUGH_4.

round1: control=01-control-off candidate=02-candidate-on paired_gain_ms=-49.419497500; median_se_difference_approx_ms=1.086277434; distance_to_bar_ms=54.019497500; three_se_threshold_ms=3.258832302; verdict=BRANCH_ITEM_NOT_PR.
  control_walls_ms=[104.843328, 104.218134, 104.440054, 105.449637]; candidate_walls_ms=[153.595041, 152.4223, 154.527336, 156.322727].
round2: control=04-control-off candidate=03-candidate-on paired_gain_ms=-48.447913000; median_se_difference_approx_ms=1.116666939; distance_to_bar_ms=53.047913000; three_se_threshold_ms=3.350000817; verdict=BRANCH_ITEM_NOT_PR.
  control_walls_ms=[105.806182, 105.822813, 105.442242, 106.411558]; candidate_walls_ms=[153.531281, 152.949969, 154.99354, 156.841811].

COLD_INCLUSIVE_SENSITIVITY_VERDICT=INCONCLUSIVE; raw first-repetition walls remain banked.
NO_SPEED_SENTENCE; Cloudy computes percentages. DECODE=FROZEN; PR=UNCHANGED; ANCHOR=UNCHANGED.
