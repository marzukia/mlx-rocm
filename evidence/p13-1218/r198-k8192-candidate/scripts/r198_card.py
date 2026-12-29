#!/usr/bin/env python3
import hashlib
import html
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "evidence/p13-1218/r198-k8192-candidate"
R191 = ROOT / "evidence/p13-1218/r191-k8192-mechanism"
BASE_RECORD = "a71c6649e3294341acc87da68180ecc17488ca99"
REFERENCE_HEAD = "9ad28c31f576d14d681ab4880dea4d61ad112af1"
LEG1_REFERENCE_COMMIT = "f10ff3b6aa41c29f3364f78391656225113374af"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reference_files = {
        "mmq.cuh": R191 / "reference/mmq.cuh",
        "mmq.cu": R191 / "reference/mmq.cu",
        "ggml-common.h": R191 / "reference/ggml-common.h",
        "config/mmq-config-rdna4.cuh": R191 / "reference/config/mmq-config-rdna4.cuh",
    }
    manifest_files = []
    for relative, source in reference_files.items():
        destination = OUT / "reference" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        manifest_files.append(
            {
                "path": relative,
                "sha256": sha(destination),
                "reference_commit": REFERENCE_HEAD,
            }
        )
    (OUT / "reference/SOURCE-COMMIT").write_text(
        f"reference_commit={REFERENCE_HEAD}\nleg1_reference_commit={LEG1_REFERENCE_COMMIT}\n"
        + "files="
        + ",".join(item["path"] for item in manifest_files)
        + "\nnote=Content-only copies from the R191 bank; git authorship is unchanged.\n"
    )
    write_json(
        OUT / "reference/SOURCE-MANIFEST.json",
        {
            "reference_commit": REFERENCE_HEAD,
            "leg1_reference_commit": LEG1_REFERENCE_COMMIT,
            "files": manifest_files,
        },
    )

    our_sources = {
        "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp": sha(
            ROOT / "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp"
        ),
        "mlx/backend/rocm/quantized/qmm.hip": sha(
            ROOT / "mlx/backend/rocm/quantized/qmm.hip"
        ),
    }
    route = [
        {
            "path": "mlx/backend/rocm/quantized/qmm.hip",
            "lines": "788-829",
            "fact": "should_use_dequant_gemm_path selects the dequant/GEMM route from shape and policy predicates.",
        },
        {
            "path": "mlx/backend/rocm/quantized/qmm.hip",
            "lines": "3993-4058",
            "fact": "qmm_prefill_use_wmma applies the nearest-M prefill choice map and WMMA fallback.",
        },
        {
            "path": "mlx/backend/rocm/quantized/qmm.hip",
            "lines": "4105-4110,4222-4265",
            "fact": "The eval path combines the route predicate with the WMMA branch conditions.",
        },
        {
            "path": "mlx/backend/rocm/quantized/qmm.hip",
            "lines": "4605-4617",
            "fact": "The non-batched down-projection call reaches dequant_rocblas_gemm with Mrun, N, and K.",
        },
        {
            "path": "mlx/backend/rocm/quantized/qmm.hip",
            "lines": "1529-1577",
            "fact": "dequant_rocblas_gemm calls hipblaslt_gemm_raw and swaps the raw M/N arguments at lines 1570-1576.",
        },
        {
            "path": "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp",
            "lines": "580-655",
            "fact": "The pipe fast path reuses a cached algorithm and workspace before a fresh heuristic.",
        },
        {
            "path": "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp",
            "lines": "765-1035",
            "fact": "The general path requests up to eight algorithms; MLX_ROCM_HIPBLASLT_TUNE can benchmark returned algorithms but is disabled by default.",
        },
        {
            "path": "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp",
            "lines": "985-1005,1131-1156",
            "fact": "The canonical pin can bypass or overwrite the per-shape heuristic; MLX_ROCM_DEQUANT_F32_PIN=0 is the existing kill-switch at lines 394-411.",
        },
        {
            "path": "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp",
            "lines": "1165-1177,1250-1264",
            "fact": "Workspace is allocated only for a positive requirement and the selected algorithm/workspace are logged as [gemm-decide].",
        },
    ]
    reference_read = [
        {
            "path": "reference/mmq.cuh",
            "lines": "969-1009",
            "fact": "ITER_K is compile-time configuration and the kb0 loop advances by blocks_per_iter=ITER_K/qk.",
        },
        {
            "path": "reference/config/mmq-config-rdna4.cuh",
            "lines": "83-90",
            "fact": "The Q8_0/J=128/fallback=false configuration uses MMQ_ITER_K and stream_k=false.",
        },
        {
            "path": "reference/mmq.cu",
            "lines": "255-275",
            "fact": "ne11 selects J_best and ntj/output grid shape, not the K-loop bounds.",
        },
        {
            "path": "../r197-accumulation-order/leg1-verdict.json",
            "lines": "projection",
            "fact": "R197 leg 1 proves FORMS_NOT_ACCUMULATION_DISTINCT for the reference projection forms at the separate leg-1 reference commit.",
        },
    ]
    candidate_change = {
        "name": "PROPOSED_MLX_ROCM_HIPBLASLT_K_SPLIT",
        "value": 4,
        "site": "mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:1035",
        "status": "PROPOSED_NEW_SINGLE_PARAMETER_NOT_PRESENT_TODAY",
        "description": "A new exact-shape selector for the K=8192 down projection requests a four-way K-split algorithm; all other shapes remain unchanged.",
        "existing_screen": "MLX_ROCM_DEQUANT_F32_PIN=0 at hipblaslt_gemm.cpp:394-411 disables the canonical pin, but only enables the general heuristic and does not prove K-chunking.",
        "reachability": "UNPROVEN_NO_EXPLICIT_K_SPLIT_SELECTOR",
        "stop_if": "The selected algorithm identity is unchanged or no K-chunked algorithm is supplied.",
    }
    options = {
        "byte_exact_rule": {
            "prediction": "NOT_BYTE_EXACT_FOR_A_TRUE_K_SPLIT",
            "mechanism": "The reference projection K-loop bounds are batch-independent, but a true K-split changes partial-sum boundaries and fixup reduction. Float32 accumulation reassociates and the existing bfloat16 store rounds the result. A pure output-tile-only change with unchanged K-loop bounds could remain byte-exact; that is a separate control.",
            "still_reorders": "K-split partial sums and fixup reduction; any attention configuration changed in the same full-model run also reorders under RULING 4275.",
            "words": "Expected identical, but this is a gate result, not an assumption.",
        },
        "option_A_tolerance": {
            "predicted_recovery_ms_per_pass_range": [6.02314625, 10.9473725625],
            "status": "NOT_MEASURED_PREDICTION_ONLY",
            "lower_bound_basis": "R189 accepted shape values: 20.81784475 - 14.7946985 = 6.02314625 ms/pass for reference-native tile/split retune.",
            "upper_bound_basis": "R191 ideal four-way split of only the incremental K delta: 20.81784475 - (6.221348 + (20.81784475 - 6.221348)/4) = 10.9473725625 ms/pass before fixup overhead.",
            "caveat": "The upper bound has zero fixup overhead and is not a measurement. No speed sentence is made in the terminal.",
        },
        "option_B_widened_store": {
            "direction": "INCREASED_MEMORY_AND_TRAFFIC",
            "output_elements": 3072 * 978,
            "bf16_store_bytes_per_pass": 3072 * 978 * 2,
            "float32_store_bytes_per_pass": 3072 * 978 * 4,
            "additional_store_bytes_per_pass": 3072 * 978 * 2,
            "additional_store_plus_one_read_bytes_per_pass": 3072 * 978 * 4,
            "basis": "Named projection output shape M=3072, N=978; store-only lower bound, excludes allocator, cache, and downstream traffic.",
            "precision_ask": "NONE_ARGUMENT; PRICED_ONLY",
        },
    }
    gates = [
        "Same-wheel flag-off control and fresh process or distinct server session per arm.",
        "Rotated arm order across repetitions; no order-dependent result is hidden.",
        "Unprofiled score-equality screen before any profiled leg.",
        "Per-run result files, manifest, SHA-256 digests, raw request/response bytes, and token ids.",
        "Token identity: 978 processed tokens and the frozen prompt id sequence in every arm.",
        "Words identical, or every delta reported in bfloat16 rounding steps against each element's own magnitude.",
        "Route proof from [qmm-path] and [gemm-decide], plus kernel trace evidence for the intended K-split.",
        "Payload-floor and analyzer-firing checks carried from R196/R197.",
        "No speed sentence in the terminal; Cloudy computes any speed statement.",
    ]
    price = {
        "card_under_this_order": "NONE",
        "build_under_this_order": "NOT_RUN",
        "gpu_run_under_this_order": "NOT_RUN",
        "score_screen": "2 runs x approximately 6 s = approximately 12 s",
        "full_rotated_card": "8 runs x approximately 4.5 s plus 24 s process/capture allowance = approximately 60 s",
        "hard_stop_seconds": 120,
        "basis": "R192 completed 4 arms in 18.009 s; R197 used fresh-process capture. Estimate is not a measurement and build time is not included.",
        "stop_on": [
            "Byte-exact rule selected and the candidate is not bit-exact: stop before profiled legs.",
            "Option A selected and words differ or the approved per-element delta gate fails.",
            "Algorithm identity does not change or the intended K-split is not observed.",
            "Token identity, payload-floor, analyzer, manifest, or digest gate fails.",
            "Any run fails or the 120 s hard stop is reached; report spent time.",
            "The operator has not selected an acceptance option; no build or card starts.",
        ],
    }
    analysis = {
        "status": "FILE_ONLY_CANDIDATE_CARD_PRE_REGISTERED",
        "base_record": BASE_RECORD,
        "shape": {"M": 3072, "N": 978, "K": 8192},
        "scope": {
            "card": "NONE",
            "build": "NOT_RUN",
            "gpu_run": "NOT_RUN",
            "decode": "FROZEN",
            "pr": "NONE",
            "merge": "NONE",
            "anchor": "UNCHANGED",
            "vllm": "UNTOUCHED",
            "speed_sentence": "NONE",
        },
        "our_source_sha256": our_sources,
        "our_route": route,
        "reference_read": reference_read,
        "reference_head": REFERENCE_HEAD,
        "leg1_reference_commit": LEG1_REFERENCE_COMMIT,
        "candidate_change": candidate_change,
        "acceptance_options": options,
        "acceptance_gates": gates,
        "price": price,
    }
    write_json(OUT / "analysis.json", analysis)
    write_json(
        OUT / "predictions.json",
        {
            "acceptance_options": options,
            "acceptance_gates": gates,
            "price": price,
            "status": "NOT_MEASURED",
        },
    )

    order = """# R198 order

Cloudy fleet order at 2026-12-22 16:35:44Z, msgId 1584972802048401468: file-only candidate card for the K=8192 down projection. No card, no build, and no GPU run. The record must name the engine selection path and a smallest single-parameter change, pre-register predictions for the byte-exact rule, option A tolerance, and option B widened store, state acceptance gates and an honest attempts-times-seconds price, and carry the RULING 4275 hygiene items. Decode remains FROZEN; no PR, merge, anchor change, or vLLM operation.
"""
    (OUT / "ORDER.md").write_text(order)
    source_read = (
        f"""# R198 source read

STATUS=FILE_ONLY_SOURCE_READ_COMPLETE; PREDICTIONS=NOT_MEASURED; CARD=NONE; BUILD=NOT_RUN; GPU_RUN=NOT_RUN.
BASE_RECORD={BASE_RECORD}
OUR_SOURCE_SHA256 hipblaslt_gemm.cpp={our_sources["mlx/backend/rocm/gemms/hipblaslt_gemm.cpp"]}; qmm.hip={our_sources["mlx/backend/rocm/quantized/qmm.hip"]}.
REFERENCE_HEAD={REFERENCE_HEAD}; LEG1_REFERENCE_COMMIT={LEG1_REFERENCE_COMMIT}; copied source bytes are content-only and git authorship is unchanged.

## Our engine route

"""
        + "\n".join(
            f"- `{item['path']}:{item['lines']}`: {item['fact']}" for item in route
        )
        + """

The R191 bank records 155 K=8192 decisions, 154 pipe and one pin_first, all with algorithm 1ea80100000000000000000000000000 and ws_needed=ws_granted=0. Zero workspace is the selected algorithm's requirement, not an allocation failure. The general heuristic can request eight algorithms, but there is no explicit K-split selector. The existing pin kill-switch is therefore a screen, not proof of a K-split.

## Reference projection and leg-1 independence

"""
        + "\n".join(
            f"- `{item['path']}:{item['lines']}`: {item['fact']}"
            for item in reference_read
        )
        + """

The reference K-loop bounds are batch-independent. What still reorders in a true K-split candidate is the partial-sum/fixup reduction and the bfloat16 store rounding; a pure output-tile-only change with unchanged K-loop bounds is the byte-exact control case.

## Candidate change

PROPOSED_MLX_ROCM_HIPBLASLT_K_SPLIT=4 at mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:1035 is a new single parameter, not an existing switch. MLX_ROCM_DEQUANT_F32_PIN=0 at lines 394-411 is the smallest existing screen and disables the canonical pin, but does not guarantee K-chunking. The candidate stops if the selected algorithm identity does not change or no K-chunked algorithm is supplied.
"""
    )
    (OUT / "SOURCE-READ.md").write_text(source_read)

    terminal = f"""# R198 terminal

STATUS=FILE_ONLY_CANDIDATE_CARD_PRE_REGISTERED; CARD=NONE; BUILD=NOT_RUN; GPU_RUN=NOT_RUN; DECODE=FROZEN; PR=NONE; MERGE=NONE; ANCHOR=UNCHANGED; VLLM=UNTOUCHED.
SHAPE=M=3072; N=978; K=8192.
OUR_ROUTE=qmm.hip:788-829,3993-4058,4105-4110,4605-4617,1529-1577; hipblaslt_gemm.cpp:580-655,765-1035,985-1005,1131-1156,1165-1177,1250-1264.
CURRENT_ALGORITHM_EVIDENCE=R191 bank: 155 K=8192 decisions; pipe=154; pin_first=1; algorithm=1ea80100000000000000000000000000; ws_needed=0; ws_granted=0; allocation_failure=false.
REFERENCE_K_LOOP=batch_independent=true; source=reference/mmq.cuh:969-1009 and reference/mmq.cu:255-275; reference_head={REFERENCE_HEAD}; leg1_reference_commit={LEG1_REFERENCE_COMMIT}.
CANDIDATE_CHANGE=PROPOSED_MLX_ROCM_HIPBLASLT_K_SPLIT=4 at hipblaslt_gemm.cpp:1035; status=PROPOSED_NEW_SINGLE_PARAMETER_NOT_PRESENT_TODAY; existing_pin_off_screen=MLX_ROCM_DEQUANT_F32_PIN=0.
BYTE_EXACT_PREDICTION=NOT_BYTE_EXACT_FOR_A_TRUE_K_SPLIT; pure_output_tile_only_control_could_be_exact=true; still_reorders=K-split partial sums, fixup reduction, and bfloat16 store rounding.
OPTION_A_PREDICTED_RECOVERY_RANGE_MS_PER_PASS=6.02314625..10.9473725625; status=NOT_MEASURED_PREDICTION_ONLY; upper_bound_fixup_overhead=excluded.
OPTION_B_ADDITIONAL_STORE_BYTES_PER_PASS=6008832; OPTION_B_STORE_PLUS_ONE_READ_DELTA_BYTES_PER_PASS=12017664; direction=INCREASED_MEMORY_AND_TRAFFIC.
ACCEPTANCE_GATES=same-wheel flag-off control; rotated arm order; score screen before profiled legs; per-run files/manifest/digests; token identity=978; words identical or per-element bfloat16-step delta; route proof; payload floor; analyzer firing; no speed sentence.
PRICE=score_screen_2_runs_approx_12s; full_rotated_card_8_runs_approx_60s; hard_stop_120s; card_spent_under_R198=0s.
STOP_ON=byte-exact failure before profiled legs; words/delta gate failure; unchanged algorithm identity; token/payload/analyzer/manifest/digest failure; any run failure; 120 s hard stop; operator has not selected an option.
NO_SPEED_SENTENCE=true.

Option A basis: lower bound is the R189 reference-native retune arithmetic 20.81784475-14.7946985=6.02314625 ms/pass; upper bound is the R191 ideal four-way incremental-K split before fixup overhead. Option B prices only the named output store: 3072*978 elements, bf16=6008832 B, float32=12017664 B, additional store=6008832 B per pass; one additional read makes the store+read delta 12017664 B. These are predictions, not measurements.
"""
    (OUT / "terminal.md").write_text(terminal)
    provenance = f"""# R198 provenance

RECORD_BRANCH=candidate/r116-retile
BASE_RECORD={BASE_RECORD}
OUR_SOURCE_SHA256 hipblaslt_gemm.cpp={our_sources["mlx/backend/rocm/gemms/hipblaslt_gemm.cpp"]}; qmm.hip={our_sources["mlx/backend/rocm/quantized/qmm.hip"]}.
REFERENCE_BANK=reference/; REFERENCE_HEAD={REFERENCE_HEAD}; LEG1_REFERENCE_COMMIT={LEG1_REFERENCE_COMMIT}.
R191_BASIS=evidence/p13-1218/r191-k8192-mechanism/; R189_BASIS=evidence/p13-1218/r189-dispatch-order/PER-SHAPE-DIFF.csv; R197_LEG1=evidence/p13-1218/r197-accumulation-order/leg1-verdict.json.
No card, build, GPU run, PR, merge, anchor change, or vLLM operation. Git authorship is unchanged.
"""
    (OUT / "PROVENANCE.md").write_text(provenance)

    option_rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{html.escape(json.dumps(value, sort_keys=True))}</td></tr>"
        for name, value in options.items()
    )
    gate_items = "".join(f"<li>{html.escape(gate)}</li>" for gate in gates)
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>R198 K=8192 candidate card</title></head><body><h1>R198 K=8192 candidate card</h1><p>FILE ONLY. Card=NONE; build=NOT_RUN; GPU run=NOT_RUN; decode=FROZEN; no speed sentence.</p><h2>Shape and candidate</h2><p>M=3072, N=978, K=8192. Proposed new single parameter MLX_ROCM_HIPBLASLT_K_SPLIT=4 at hipblaslt_gemm.cpp:1035. The existing MLX_ROCM_DEQUANT_F32_PIN=0 switch is only a heuristic screen.</p><h2>Pre-registered acceptance options</h2><table><tr><th>option</th><th>prediction and basis</th></tr>{option_rows}</table><h2>Gates</h2><ul>{gate_items}</ul><h2>Price and stop</h2><p>{html.escape(json.dumps(price, sort_keys=True))}</p><p>Evidence: evidence/p13-1218/r198-k8192-candidate/. Source hashes and reference provenance are in SOURCE-READ.md and PROVENANCE.md.</p></body></html>
"""
    (OUT / "report.html").write_text(doc)
    print(f"R198_CARD=PRE_REGISTERED output={OUT}")


if __name__ == "__main__":
    main()
