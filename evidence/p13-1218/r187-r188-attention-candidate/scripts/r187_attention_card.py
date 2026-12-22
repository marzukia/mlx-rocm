#!/usr/bin/env python3
import html
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]

change = {
    "name": "REFERENCE_STYLE_16_ROW_X_4_HEAD_SLOT_PARTITION",
    "status": "PROPOSED_NOT_BUILT",
    "environment": "MLX_ROCM_REFERENCE_PARTITION=1; split_count=4; grid=kv_heads*ceil(qL/16)*B; head_slots=4",
    "sites": [
        {"path": "mlx/backend/rocm/flash_attention_wmma.hip", "lines": "983-1014", "change": "Replace the fixed 64-row, one-head, no-split host partition with a 16-row, four-head-slot, split-KV partition; preserve BN=64 and DW=128."},
        {"path": "mlx/backend/rocm/flash_attention_wmma.hip", "lines": "1167-1169", "change": "Add the matching launch and combine path for the new partition; do not reuse the closed 32x32x64 retile route."},
    ],
}
geometry = {
    "reference_workgroups": "(15872/32)*(4/4)*(1/1)=496",
    "ours_workgroups": "(3072/128)*(16/1)*(1/1)=384",
    "reference_allocated_rows": "496*(16*4)=31744",
    "ours_allocated_rows": "384*64=24576",
    "allocated_row_delta": "496*(16*4)-384*64=7168",
    "row_byte_model": "7168*256=1835008 bytes per 256-byte row tensor; actual scratch and store traffic NOT_MEASURED",
}
prediction = {
    "model": "REFERENCE_PARITY_NOT_OCCUPANCY_RATIO",
    "ours_ms_per_pass": 34.325,
    "reference_ms_per_pass": 10.222,
    "arithmetic": "34.325 - 10.222 = 24.103 ms/pass recovery; target attention share=10.222 ms/pass",
    "expected_recovery_ms_per_pass": 24.103,
    "expected_attention_ms_per_pass": 10.222,
    "status": "NOT_MEASURED",
    "floor_note": "No measured copy-rate or instruction-throughput floor is banked; shape bytes and FLOPs are context, not a claimed hardware floor.",
}
options = {
    "byte_exact_rule": {
        "prediction": "NOT_BYTE_EXACT_FOR_REFERENCE_STYLE_SPLIT_COMBINE",
        "byte_exact_condition": "Preserve full D=128, K-loop bounds, online-softmax accumulation, P@V accumulation, and combine reduction order so the current output digest is unchanged.",
        "not_byte_exact_condition": "A stream-K or parallel-KV partition that changes partial-sum boundaries or fixup reduction reorders the sum and is C13 territory.",
        "pure_grid_control": "A grid-only change with unchanged reduction order could remain byte-exact and is a separate control.",
    },
    "option_A_tolerance": {
        "prediction": "WORDS_EXPECTED_IDENTICAL; LOGITS_DELTAS_EXPECTED_NONZERO",
        "gate": "Report every delta in bfloat16 rounding steps against each element's own magnitude; no numeric tolerance is pre-approved.",
        "stop": "Stop if words differ or the approved per-element delta gate fails.",
    },
    "option_B_widened_store": {
        "prediction": "INCREASED_ALLOCATED_ROWS_AND_SCRATCH",
        "allocated_row_delta": geometry["allocated_row_delta"],
        "byte_model": geometry["row_byte_model"],
        "precision_ask": "NONE_ARGUMENT; PRICED_ONLY",
        "status": "NOT_MEASURED",
    },
}
gates = [
    "Same-wheel flag-off control and a fresh process or distinct server session per arm.",
    "Rotated arm order across repetitions; no order-dependent result is hidden.",
    "Unprofiled score-equality screen before any profiled leg.",
    "Per-run result files, manifest, SHA-256 digests, raw request/response bytes, and token ids.",
    "Token identity: 978 processed tokens and the frozen prompt id sequence in every arm.",
    "Words identical, or every delta reported in bfloat16 rounding steps against each element's own magnitude.",
    "Route proof from [qmm-path] and [gemm-decide], plus kernel trace evidence for the intended 16-row by 4-head-slot partition and combine path.",
    "Payload-floor and analyzer-firing checks carried from R196/R197.",
    "Manifest generated from git ls-files after commit and md5sum -c verified against the committed tree; no untracked files at exit.",
    "No speed sentence in the terminal; Cloudy computes any speed statement.",
]
price = {
    "under_this_order": {"attempts": 0, "seconds": 0, "build": "NOT_RUN", "card": "NONE", "gpu_run": "NOT_RUN"},
    "if_authorized": {
        "score_screen": "2 attempts x 6 s = 12 s",
        "timed_card": "8 attempts x 4.5 s + 24 s process/capture = 60 s",
        "total": "12 + 60 = 72 s",
        "hard_stop_seconds": 120,
    },
    "stop_on": [
        "Byte-exact rule selected and the candidate is not bit-exact: stop before profiled legs.",
        "Option A selected and words differ or the approved per-element delta gate fails.",
        "Route proof does not show the intended partition and combine path: ROUTE_NOT_TAKEN and no speed sentence.",
        "Token identity, payload-floor, analyzer, manifest, or digest gate fails.",
        "Any run fails or the 120 s hard stop is reached; report spent time.",
        "The operator has not selected an acceptance option: no build or card starts.",
    ],
}
analysis = {
    "status": "FILE_ONLY_ATTENTION_CANDIDATE_CARD",
    "ruling": "RULING 4281 next free item",
    "change": change,
    "geometry": geometry,
    "prediction": prediction,
    "acceptance_options": options,
    "gates": gates,
    "price": price,
    "controls": {"build": "NOT_RUN", "card": "NONE", "gpu_run": "NOT_RUN", "decode": "FROZEN", "pr": "NONE", "merge": "NONE", "anchor": "UNCHANGED", "vllm": "UNTOUCHED", "speed_sentence": "NONE"},
    "no_speed_sentence": True,
}
(OUT / "analysis.json").write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
(OUT / "predictions.json").write_text(json.dumps({"prediction": prediction, "geometry": geometry, "acceptance_options": options, "price": price, "status": "NOT_MEASURED"}, indent=2, sort_keys=True) + "\n")
terminal = f"""# R187/R188 attention candidate card

STATUS=FILE_ONLY_ATTENTION_CANDIDATE_CARD; BUILD=NOT_RUN; CARD=NONE; GPU_RUN=NOT_RUN; DECODE=FROZEN; NO_SPEED_SENTENCE.
CHANGE={change['name']}; SITES=mlx/backend/rocm/flash_attention_wmma.hip:983-1014 and :1167-1169; STATUS=PROPOSED_NOT_BUILT; IMPLEMENTATION=MLX_ROCM_REFERENCE_PARTITION=1; SPLIT_LAUNCHES=4; GRID=kv_heads*ceil(qL/16)*B.
GEOMETRY=reference_workgroups=496; ours_workgroups=384; reference_allocated_rows=31744; ours_allocated_rows=24576; allocated_row_delta=7168.
PREDICTION={prediction['arithmetic']}; STATUS=NOT_MEASURED; MODEL=REFERENCE_PARITY_NOT_OCCUPANCY_RATIO.
ACCEPTANCE_BYTE_EXACT_RULE={options['byte_exact_rule']['prediction']}; BYTE_EXACT_CONDITION={options['byte_exact_rule']['byte_exact_condition']}
ACCEPTANCE_OPTION_A_TOLERANCE={options['option_A_tolerance']['prediction']}; STOP={options['option_A_tolerance']['stop']}
ACCEPTANCE_OPTION_B_WIDENED_STORE={options['option_B_widened_store']['prediction']}; BYTE_MODEL={options['option_B_widened_store']['byte_model']}
PRICE_UNDER_THIS_ORDER=0 attempts x 0 s; IF_AUTHORIZED=2 attempts x 6 s + 8 attempts x 4.5 s + 24 s process/capture = 72 s; HARD_STOP_S=120.
GATES={len(gates)} required gates in analysis.json; no untracked files at exit.
SCOPE=build=NOT_RUN; card=NONE; gpu_run=NOT_RUN; decode=FROZEN; pr=NONE; merge=NONE; anchor=UNCHANGED; vllm=UNTOUCHED.
NO_SPEED_SENTENCE; Cloudy computes every percentage.
"""
(OUT / "terminal.md").write_text(terminal)
source = """# R187/R188 source read

- Our host fixes the 64-row/64-column default and derives the launch grid at mlx/backend/rocm/flash_attention_wmma.hip:983-1014; the launch templates are at :1167-1169.
- The candidate implementation uses MLX_ROCM_REFERENCE_PARTITION=1, four split launches, and a two-dimensional head-slot block; the host prints expected output tiles and allocated rows before timing.
- R190 work-equivalence records reference 496 workgroups versus ours 384 and names the reference 16-query-row by 4-head-slot partition with stream-K/parallel-KV decomposition and a combine path.
- R185 records ours=34.325 ms/pass and reference=10.222 ms/pass; its occupancy-ratio prediction was refuted, so this card uses direct reference-parity arithmetic rather than an occupancy ratio.
- R197 records REFERENCE_PARTITION_SENSITIVE and ACCUMULATION_DISTINCT; exactness therefore remains a gate, not an assumption.
- RULING 4264 ordered the R187 floor read and the R188 card; this file is the file-only candidate card ordered by RULING 4281.
"""
(OUT / "SOURCE-READ.md").write_text(source)
provenance = """# R187/R188 card provenance

BASIS=accepted banked R185, R190, R197, and RULING 4264/4281 records; no new GPU run, build, card, PR, merge, anchor change, or vLLM operation.
PREDICTION=34.325 - 10.222 = 24.103 ms/pass recovery; target=10.222 ms/pass; NOT_MEASURED.
GEOMETRY=reference (15872/32)*(4/4)=496; ours (3072/128)*(16/1)=384; allocated-row delta 496*(16*4)-384*64=7168.
Git authorship is unchanged. All predictions and prices are file-only until an acceptance option and build decision are issued.
"""
(OUT / "PROVENANCE.md").write_text(provenance)
rows = "".join(f"<li><strong>{html.escape(key)}</strong>: {html.escape(str(value))}</li>" for key, value in (("status", analysis["status"]), ("change", change["name"]), ("prediction", prediction["arithmetic"]), ("price under this order", "0 attempts x 0 s"), ("if authorized", "72 s"), ("gates", len(gates))))
(OUT / "report.html").write_text(f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>R187/R188 attention candidate card</title></head><body><h1>R187/R188 attention candidate card</h1><p>FILE ONLY. Build=NOT_RUN; card=NONE; GPU run=NOT_RUN; decode=FROZEN; no speed sentence.</p><ul>{rows}</ul><p>Evidence: evidence/p13-1218/r187-r188-attention-candidate/.</p></body></html>\n")
print(f"R187_ATTENTION_CARD=WRITTEN output={OUT}")
