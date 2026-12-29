#!/usr/bin/env python3
"""Generate the preserved R250A P1 stoppage terminal without another run."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    analysis = json.loads((ROOT / "attempt1/analysis.json").read_text())
    phase = analysis["phases"][0]
    server_log = (ROOT / "attempt1/P1-server.log").read_text(errors="replace")
    error_lines = [
        line
        for line in server_log.splitlines()
        if "LLVM ERROR" in line or "Disk quota exceeded" in line
    ]
    result = [
        "# R250A graded-pair yardstick result",
        "",
        f"Status: GATE_FAIL. The single attempt stopped at P1 before any measured repetition; session rc=1, error {analysis['error']}, elapsed {analysis['session']['elapsed_s']} s. No P2, P3 or P4 ran and no retry was made.",
        "",
        "## P1 phase evidence",
        "",
        f"- Phase: {phase['label']}; start {phase['start_iso']}; done {phase['end_iso']}; status {phase['status']}; error {phase['error']}.",
        f"- Reference server md5: {phase['reference_server_md5']}; GGUF md5: {phase['gguf_md5']}; prompt_n gate: {phase['prompt_n']}.",
        f"- Measured walls: {json.dumps(phase['walls_ms'])}; median: {phase['median_ms']}; spread: {phase['spread_ms']}.",
        f"- Server error lines: {json.dumps(error_lines)}.",
        f"- Lock: {analysis.get('lock_path', '/var/tmp/gpu.lock.1')}; pre-arm occupants and settled free-memory samples are preserved in attempt1/session.log.",
        "",
        "## Session reads",
        "",
        "- No graded wall was produced. P2 control, P3 candidate and P4 yardstick were not run.",
        "- The R250 C1 wall remains in its own evaluator-defect bank and is never averaged with this attempt.",
        "",
        "## Provenance",
        "",
        "- Control wheel md5: 637ff91e27b1ed966bec41335bd6e674.",
        "- Candidate wheel md5: 2c9dfd4e5611b5defd39e3d745d4c95d.",
        "- Window A driver md5: 827fc065c4d507d7549af16a45b98846.",
        "- Original runner md5: a000331642195c939c6a850417ff4fb9.",
        "- Reference server md5: 3c1f5c632b780f3ec521526ed8a96f6b.",
        "- GGUF md5: 638ab78d9a60d636c768b0f0dbf9dcf7.",
        "- Decode: FROZEN. Anchors: UNCHANGED. vLLM: UNTOUCHED. PR: UNCHANGED.",
        "",
    ]
    (ROOT / "RESULT.md").write_text("\n".join(result))
    terminal = [
        "# R250A terminal",
        "",
        f"Session=GATE_FAIL attempt=1 start={analysis['session']['start_iso']} done={analysis['session']['done_iso']} elapsed_s={analysis['session']['elapsed_s']} lock=/var/tmp/gpu.lock.1",
        f"Error={analysis['error']}",
        "CAUSE=UNNAMED",
        "Publication=MILLISECONDS_ONLY",
        "",
        "## P1 terminal",
        "",
        f"- P1 status={phase['status']} start={phase['start_iso']} done={phase['end_iso']} error={phase['error']} reference_server_md5={phase['reference_server_md5']} gguf_md5={phase['gguf_md5']} prompt_n={phase['prompt_n']} median_ms={phase['median_ms']} spread_ms={phase['spread_ms']} walls={json.dumps(phase['walls_ms'])}.",
        f"- server_error_lines={json.dumps(error_lines)}",
        "- P2, P3 and P4: NOT_RUN. No retry inside this round.",
        "",
        "## Opening and lock witness",
        "",
        "- Lock path: /var/tmp/gpu.lock.1; append succeeded.",
        "- Pre-arm occupants and ten settled free-memory samples are in attempt1/session.log.",
        "- The dry run resolved all four commands and printed both wheel md5s, the reference server md5 and the GGUF md5.",
        "",
        "## Provenance",
        "",
        "- control_wheel_md5=637ff91e27b1ed966bec41335bd6e674",
        "- candidate_wheel_md5=2c9dfd4e5611b5defd39e3d745d4c95d",
        "- window_a_driver_md5=827fc065c4d507d7549af16a45b98846",
        "- original_runner_md5=a000331642195c939c6a850417ff4fb9",
        "- reference_server_md5=3c1f5c632b780f3ec521526ed8a96f6b",
        "- gguf_md5=638ab78d9a60d636c768b0f0dbf9dcf7",
        "- decode=FROZEN anchors=UNCHANGED vllm=UNTOUCHED pr=UNCHANGED",
        "",
    ]
    (ROOT / "TERMINAL.md").write_text("\n".join(terminal))
    print(
        json.dumps(
            {
                "result": str(ROOT / "RESULT.md"),
                "terminal": str(ROOT / "TERMINAL.md"),
                "status": analysis["status"],
                "error": analysis["error"],
                "server_error_lines": error_lines,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
