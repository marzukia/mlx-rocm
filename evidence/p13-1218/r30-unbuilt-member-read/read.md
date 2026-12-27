# R30 unbuilt-member source read

STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R30_UNBUILT_MEMBER_READ; PREDICTED_CEILING_CONTEXT_ONLY.

PROVENANCE: our source mlx/backend/rocm/flash_attention_wmma.hip; reference source evidence/p13-1218/reference-source/fattn-mma-f16.cuh; R22 and R25 banked JSON inputs. Source checks={"our_global_scratch": true, "reference_shared_tiles": true}.

SAME CLASS: D=128 head dimension and 64-column tile class; dtype class=16-bit floating point; exact dtype labels=bf16 versus f16; exact_dtype_match=False.

DISCRIMINATING DIFFERENCE: Global S/V scratch in our WMMA kernel versus shared K/V tiles in the reference form. Our citations=mlx/backend/rocm/flash_attention_wmma.hip:190-206,337-458,490-532; reference citations=evidence/p13-1218/reference-source/fattn-mma-f16.cuh:1234-1260.

PREDICTED CEILING CONTEXT: retained class-total numerator=28.500003800 ms minus reference denominator=9.428890000 ms gives 19.071113800 ms. The measured WMMA-route cross-check uses numerator=27.502008000 ms and denominator=9.444851000 ms, giving 18.057157000 ms against the retained 19.071113800 ms ceiling. Neither value is a measured candidate saving.

REFERENCE TOTAL RECONCILIATION: value A=9.428890000 ms from the R22 profiled-a class rollup; value B=9.444851000 ms from the R25 reference-route cross-check; delta=0.015961000000 ms. Both are labelled and neither is silently swapped.

MEMBER STATE: UNBUILT_NEVER_REFUTED_BY_MEASURED_NEGATIVE. The gate need is 17.80 ms; the 8.0 ms member bar is a lane gate, not an operator line.

CAVEATS: this is a source read, not a build or a new measurement. The exact dtype labels differ. The predicted values are ceilings or cross-implementation context, not an isolated saving from the one named difference. No anchor percentage, build, PR, merge, or R28 attempt 4 is claimed.
