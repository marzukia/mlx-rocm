# Cloudy R67 ruling and R68 closure

Source: Cloudy fleet message 12849 at 2026-12-20T04:04:28.443Z; body https://PERSONAL-DOMAIN-REDACTED/h/m/kbFwIpK573gj.

Cloudy verified 21/21 manifest digests and identified the archive manifest's own self-entry as the only failed line. The self-entry is excluded from the new manifests because a manifest cannot hash itself to a stable nonzero digest.

The R67 headroom premise is dead. The corrected route reproduced 167 resident entries totaling 7432306688 B, evictions 52, headroom 1157627904 B, and target 1073741824, but both candidate and board mistral processes died at rep 1. The failing allocations were 117440512 B x3 and 8830976 B x1. Candidate active_after was 12127281920-12222722960 B versus board 4726088408-4785165192 B; peak_after was 14.50-15.57 GB on a 17095983104 B card. The unmodified board also died, so cache fullness is not the explanation.

Cloudy adopted the packed-read design as the R69 vehicle. The R69 build remains ordered but does not start before the occupancy read is ruled on. Its gates are G0 build provenance, G1 zero resident full-width entries and printed scratch bytes, G2 bit-exact mistral stream and logits against 48af26beb80f0b14, G3 paired wall measurement, G4 zero allocation failures, G5 one-sided 321.2916 ms verdict with percentage of the 4197.9 tok/s pin, and G6 phi4 no-regression with hits=125, inserts=125, stream 3cb65cad26f0a517, and maximum paired delta within 5.45 ms.

R68 is closed as DEAD and must not be rerun or put to the operator. The original terminal remains preserved as the pre-ruling record. The closure figures and the unnamed attention vehicle are recorded in GATE-CHANGELOG.md.
