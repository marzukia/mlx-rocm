# R40x ruling and record corrections

Cloudy ruled R40x attempt 2 ACCEPTED AS EXECUTED with verdict `MEASURED_NO_GAIN` at record `8b06f88`. Primary board-minus-candidate-on was `0.1463250955566764 ms` against the unchanged 12 ms bar; decode remained frozen.

Record item 1: board legs no longer export `MLX_ROCM_PV_HOIST` when the wheel does not read it. The deferred launcher fix is in `launcher-fix/`; its focused test passed with empty board variables and `INERT_FLAG` preserved. No R40x GPU rerun was performed.

Record item 2: occupancy citations now name wheel MD5 and template instantiation and are not carried across kernels. The board wheel `637ff91e27b1ed966bec41335bd6e674` and candidate wheel `01fc70ed03dabca54b333821ebd0f839` both use template `_ZN3mlx4core4rocm22kernel_sdpa_flash_wmmaI12hip_bfloat16Lb1ELi128ELi64ELi64EEEvPKT_S6_S6_PS4_PfS8_NS1_12FAWmmaParamsE`; the measured value was 164 registers on both wheels. `launcher-fix/occupancy-symbols.txt` preserves the `md5sum` and `nm` evidence.
