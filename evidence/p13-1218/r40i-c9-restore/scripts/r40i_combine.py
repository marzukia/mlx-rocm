#!/usr/bin/env python3
"""Create the combined three-session R40i record surface."""

import html
import json
from pathlib import Path

ROOT = Path("/tmp/r116-record-consolidation/evidence/p13-1218/r40i-c9-restore")


def load(relative):
    return json.loads((ROOT / relative).read_text())


def main():
    final = load("analysis.json")
    partial = load("partial/analysis.json")
    third = load("third/analysis.json")
    top10 = load("top10/analysis.json")
    sessions = {
        "partial": {
            "path": "partial/",
            "session": partial["session"],
            "analysis": "partial/analysis.json",
            "terminal": "partial/terminal.md",
        },
        "final": {
            "path": "./",
            "session": final["session"],
            "analysis": "analysis.json",
            "terminal": "terminal.md",
        },
        "third": {
            "path": "third/",
            "session": third["session"],
            "analysis": "third/analysis.json",
            "terminal": "third/terminal.md",
        },
        "top10": {
            "path": "top10/",
            "session": top10["session"],
            "analysis": "top10/analysis.json",
            "terminal": "top10/terminal.md",
        },
    }
    combined = {
        "status": "R40I_COMBINED_THREE_SESSION_BANK",
        "sessions": sessions,
        "partial_comparison": partial["comparison"],
        "final_comparison": final["comparison"],
        "third_comparison": third["comparison"],
        "top10": top10,
        "notes": [
            "The partial session is retained as superseded evidence.",
            "The final and third sessions are separate capped runs.",
            "No percentage is published in the combined terminal.",
        ],
    }
    (ROOT / "combined-analysis.json").write_text(
        json.dumps(combined, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R40i combined three-session terminal",
        "",
        f"STATUS: {combined['status']}.",
        f"PARTIAL_SESSION {json.dumps(partial['session'], sort_keys=True)}",
        f"FINAL_SESSION {json.dumps(final['session'], sort_keys=True)}",
        f"THIRD_SESSION {json.dumps(third['session'], sort_keys=True)}",
        f"TOP10_SESSION {json.dumps(top10['session'], sort_keys=True)}",
        f"PARTIAL_COMPARISON {json.dumps(partial['comparison'], sort_keys=True)}",
        f"FINAL_COMPARISON {json.dumps(final['comparison'], sort_keys=True)}",
        f"THIRD_COMPARISON {json.dumps(third['comparison'], sort_keys=True)}",
        f"TOP10_FINDING {json.dumps(top10['operator_finding'], sort_keys=True)}",
        "ASSERTIONS: decode frozen; no percentages in this terminal.",
        "",
    ]
    terminal = "\n".join(lines)
    if "%" in terminal:
        raise RuntimeError("percentage sign found in combined terminal")
    (ROOT / "combined-terminal.md").write_text(terminal)
    (ROOT / "combined-terminal.html").write_text(
        '<!doctype html>\n<html><head><meta charset="utf-8"><title>R40i combined terminal</title></head><body><pre>\n'
        + html.escape(terminal)
        + "\n</pre></body></html>\n"
    )
    index = """# R40i session index

- partial/: superseded 72-second no-flag session; see partial/terminal.md.
- final/: 197-second 2x2, trace pair, and conditional battery; see terminal.md and battery-terminal.md.
- third/: 66-second route=on session; see third/terminal.md.
- top10/: 11-second full-logits and top-10 capture; see top10/terminal.md.
"""
    (ROOT / "SESSION-INDEX.md").write_text(index)
    print(
        json.dumps(
            {
                "status": combined["status"],
                "sessions": list(sessions),
                "top10_verdict": top10["top10_stability"]["verdict"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
