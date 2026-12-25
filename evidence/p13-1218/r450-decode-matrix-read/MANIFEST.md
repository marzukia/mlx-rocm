# R450 decode-matrix read bank

- Scope: zero-card source and artifact read, banked before the ordered flag-gated build and paired arms. Product source is merged main `5708a002`; record branch head is `25aec63c`.
- Candidate: one flag-gated packed word-output projection using the existing quantized holder weights. Byte-floor pricing marks it build-worthy; no candidate saving is claimed until the paired arms measure it.
- Source evidence: `SOURCE-QUOTES.txt` carries the current multiply and packed-counter lines. `MODEL-SHAPES.json` carries the inspected quantization metadata and tensor shapes. `PRICING.json` carries the measured-rate arithmetic and both shortfall comparisons.
- Bandwidth: `556863422598.1176 B/s`, from `evidence/p13-1218/r19-split-key-read/r19_price.json` at `rate_correction.measured_rate_B_per_s`; the supplied `1790000000000 B/s` value is not used.
- R449 corrections: `R449-RULING-CORRECTIONS.md` records the capture-line and battery-gate corrections. The original R449 analysis is preserved separately.
- Hashes: `MD5SUMS` covers every payload file except this manifest and `MD5SUMS` itself.
