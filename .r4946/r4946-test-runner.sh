#!/bin/bash
# R4946 targeted tests: python/tests/test_quantized.py, one process per
# method, crash-isolated, per-method 120 s bound (the r4917 unittest
# protocol). The arm venv python is verified to import mlx.core before
# any method runs (the r4942 audit's ModuleNotFoundError failure mode):
# a broken venv is an error, not 47 silent fails. The pass/skip/fail
# sets are compared between the base and candidate wheels.
set -u
ARM=$1
PY=/home/andryo/.venvs/mlx-rocm-r4946-$ARM/bin/python
REPO=/var/tmp/r4946-$ARM
OUT=$REPO/tests-$ARM
mkdir -p "$OUT"
if ! "$PY" -c "import mlx.core" > "$OUT/import-check.log" 2>&1; then
  echo "TEST-IMPORT-FAIL arm=$ARM $(date -u)" > "$OUT/session.log"
  cat "$OUT/import-check.log" >> "$OUT/session.log"
  exit 3
fi
echo "TEST-IMPORT-OK arm=$ARM $(date -u)" >> "$OUT/session.log"
cd "$REPO/python/tests"
TESTS="test_quantize_dequantize test_mxfp4_quantize_dequantize test_mxfp8_quantize_dequantize test_mxfp8_block_scale_does_not_saturate test_nvfp4_quantize_dequantize test_qqmv test_qqmm test_qqmm_global_scale_matrix_kernels test_qmm test_qmm_large_dims test_qmm_non_transposed test_qmm_small_m_block test_qmm_vjp test_qmm_jvp test_qmm_shapes test_qmv test_fp_qmv test_fp_qmv_large_output test_qmv_wide test_qvm test_qvm_splitk test_qvm_splitk_multi_row test_fp_qvm test_fp_qmm_non_multiple_of_32 test_fp_qmm_non_multiple_of_32_vjp test_fp_gather_qmm_non_multiple_of_32 test_mode_error_cases test_throw test_small_matrix test_non_multiples test_qmv_small_non_multiples test_gather_qmm test_gather_qqmm test_gather_qqmm_global_scale_matrix_paths test_qmm_fp_type test_gather_matmul_grad test_gather_qmm_matrix_path test_gather_qmm_sorted test_gather_qmm_sorted_nax_large_m test_gather_qmm_sorted_sliced_weight test_gather_qmm_sorted_unaligned_k test_gather_qmm_grad test_shape test_vjp_scales_biases test_fp_vjp_scales_throws test_gather_qmm_global_scale test_quantize_strided"
echo "TEST-START $(date -u) arm=$ARM py=$PY repo=$REPO methods=$(echo $TESTS | wc -w)" > "$OUT/session.log"
total=0 pass=0 skip=0 fail=0
for t in $TESTS; do
  total=$((total + 1))
  timeout 120 "$PY" -m unittest "test_quantized.TestQuantized.$t" -v > "$OUT/$t.log" 2>&1
  rc=$?
  summary=$(grep -aE "^(OK|FAILED|SKIPPED)" "$OUT/$t.log" | tail -1)
  if echo "$summary" | grep -q "skipped"; then v=SKIP; skip=$((skip + 1))
  elif echo "$summary" | grep -q "^OK"; then v=PASS; pass=$((pass + 1))
  else v=FAIL; fail=$((fail + 1)); fi
  echo "M $t rc=$rc $v $summary" >> "$OUT/session.log"
done
echo "TEST-DONE $(date -u) arm=$ARM total=$total pass=$pass skip=$skip fail=$fail" >> "$OUT/session.log"
grep "^M " "$OUT/session.log" > "$OUT/summary.txt"
exit 0
