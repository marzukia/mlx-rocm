# R449 ruling corrections

- The original R449 analysis is preserved as `evidence/p13-1218/r449-decode-partition/R449-ORIGINAL-GATE-ANALYSIS.json`.
- Capture record: the DRY record's `capture_lines=1` is now stated directly. `actual_captured_node_records=0` remains a separate field for the stricter captured-node grep; the raw log and `capture-lines.txt` are unchanged.
- Battery gate: the original `inside_own_spread=false` is preserved in the original analysis. The corrected analysis uses the ruling's battery own spread `6.097575246046592 ms` and records `inside_own_spread=true` for the per-step delta `-0.31460400731366533 ms`.
- Instrument fix: `evidence/p13-1218/r449-decode-partition/scripts/r449_gate_fix.py` contains the gate helper and a self-test using the ruling inputs. The helper returns `inside_own_spread=true`; it was executed with assertion success.
- No card run or raw measurement was changed by these corrections.
