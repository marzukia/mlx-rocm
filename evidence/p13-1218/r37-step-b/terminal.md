# R37 STEP B terminal

STATUS: CLOSED_NOT_DELIVERABLE_WALL_NEGATIVE_AND_NOT_BIT_EXACT.
BLOCKED_WORK:
OPERATOR_NUMERICS_DECISION_REQUIRED: false.

CLOUDY RULING: 2026-12-21T14:17Z, with the 14:22Z label correction. Build 143 s rc=0 at approved repair 9ef2512. Configure rc=0, ROCm line present, and ROCm symbol census=45882. Candidate wheel md5=626ab7a15edfd0e42482c35b4c64107a; board wheel md5=50a0925663a0b98c6d6d47e49afdf8c6. Route gate PASS and all four arms rc=0. STEP B is CLOSED_NOT_DELIVERABLE_WALL_NEGATIVE_AND_NOT_BIT_EXACT; blocked_work is empty.

NUMERICS: 200063 of 200064 score entries differ. max_abs=0.3453540802001953; mean_abs=0.05134985135702544. Words and top-10 are identical and widths are unchanged. The change is NOT bit-exact. The final family verdict is CLOSED AS NOT DELIVERABLE; no round 4 and no PR. The branch remains a branch item because a net-negative is never a PR.

CLOUDY WALL RULING: the wall is CLOSED on the measured negative; candidate 10.38 ms slower and pooled matched gain=-10.79 ms. Non-exactness is a second independent reason. Raw statistics remain: board cross-round median=150.8461 ms; candidate=161.2269 ms; gain=-10.3808 ms. Three-times band=31.144 ms; gain_exceeds_3x_band=false; analyzer verdict=UNRESOLVED_AT_THIS_N is superseded as a route by the latest closure label. Position term=+4.688 ms, with position 2 slower.

MATCHED-POSITION ANALYSIS: pooled control=150.43771243654191 ms; pooled candidate=161.22689645271748 ms; pooled gain=-10.789184016175568 ms. Median-of-position-means control=151.52802628775436 ms; candidate=161.39664116781205 ms; gain=-9.868614880057692 ms. Matched-position gains=-7.322425022721291 ms and -13.439228991046548 ms. Candidate band=10.38141711615026 ms; three-times band=31.14425134845078 ms. No rep exceeded 200 ms; no matched position was excluded.

CHURN_STATE_LABEL: all four arms ran CHURNED. Churned board medians 150.127 and 151.566 ms are +5.1 to +6.5 ms above the graded 145.0205 ms churn-free figure. This session is internally comparable and externally NOT comparable to the graded number.

FAMILY CONTACTS: r79 was neutral-in-band with board outliers; r111 was +1.34 ms with moved scores; r111-port was -10.38 ms with moved scores. The register-resident family is closed at three data points. R39 no-card S GEMM and P convert reads are ordered separately.

ELAPSED FROM OWN STAMPS: configure=7 s; build/install=143 s; arms=9, 7, 8, and 7 s. Decode stayed FROZEN_NO_DECODE_ARM and FA_PROFILE was absent.

RAW PROVENANCE: scrubbed copies of the four result.json files, build.env, build-driver.log, driver.log, and step-b-analysis.json are included. Local paths are represented by <HOME>; the original raws remain on Thebox under <HOME>/r37-step1-rocm6-20261222.
