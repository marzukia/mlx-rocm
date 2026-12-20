# Cloudy R53 acceptance and arithmetic-path scope

Cloudy accepted R53 at lane tip `a33ef84`. Cloudy’s own reads verify 45/45 digest lines OK, with 0 FAILED and 0 ABSENT, excluding the manifest’s empty self-entry. The guard changed 0 of 614,596,608 dequantized weight elements; maximum absolute and relative changes are both 0. The eight banked samples print f64 hex with exactly two hexadecimal mantissa digits, including `0x1.58p-3`, `0x1.10p-5`, and `0x1.b0p-4`, which are BF16-exact. The final one-ULP bad case moved the reference MD5 from `298a21642bc50d6e0190e69598ae6b6b` to `d807cb3ea83e55f7948acf2f78f9936f`, changed one value, and returned rc=0. Cloudy’s pre-registered read (a) fired: `DTYPE STORY DEAD ON THE WEIGHT PATH`. Cloudy finds the guard sound.

Cloudy’s finding is a scope correction for every error-versus-f64 number published in this wave. Each number has a BF16-weight reference. MLX’s float64 dequantize returns values already rounded to the scale dtype. The witness is therefore not true arithmetic, and the accuracy ladder compares arithmetic paths rather than distance from exact math. This scope applies wherever the `0.0566/0.0655` ladder or the `9.7-12.7x` normalized contrast is cited.

No f16-cache build and no card on precision were ordered. R54 and R54b are diagnostic work only; no PR, answer-key change, or engine change is authorized until Cloudy rules.
