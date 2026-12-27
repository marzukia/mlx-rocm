# P13.2b cope-check file-only correction record

Provenance: correction commits `13696c0` on `cope/1219z`, `b5e8673` on `cope/1219b`, `9af803e` on `cope/1219c`, and `3d363d8` on `cope/1219e`; stale-fit correction `15f77d8` on `gdn-fused`. The card branches remain unmerged. No PR or merge was performed by this record.

## Percentage sweep

The phi4-mini figure is 65.57%, not 63.0%, and the shortfall to the 80% line is 14.43 points. The recomputation is `978 / 0.1552205 = 6,300.714 tok/s`; `6,300.714 / 9,609.1 = 65.57%`; `80.00 - 65.57 = 14.43`. Rounded publication is 65.6% and 14.4 points. The corrected end-wall range is 64.49–66.79% for 152.378–157.832 ms.

## Dense-share configuration label

The dense replay arms ran with `MLX_ROCM_DEQUANT_F32_PIN=0`, while the layer-fit bank used the default `path=pin_first` configuration. The arithmetic `1.2712492753 / 4.541287 = 27.99%` and `1.404858 / 4.541287 = 30.94%` reproduces, but it is not a same-configuration measurement. The r28a1 bound is 4.495 ms per 32 layers, or 0.1405 ms/layer, equal to 3.09% of the 4.5413 ms layer wall; the share moves by less than one percentage point. The cross-session caveat does not cover this configuration difference.

## Stale-fit pointer

The rejected all-five fit with `b_ms_per_layer=4.629642` and `eighty_line_gap_ms=26.9` is superseded by the accepted steady line `wall(L) = 5.811665 + 4.541287*L ms`, with relative slope SE 0.1885%. The retired slope and gap must not be quoted as current results.

## Card provenance and exact checks

The producing fleet jobs are z=4113, b=4115, c=4118, d=4120, and e=4126. The earlier claim that c and d both used job 4120 is refuted: c's header has no auditor-job stamp, and its producing run is 4118.

Exact header check: `cd "$HOME/projects/mlx-rocm-dev" && for b in cope/1219z cope/1219b cope/1219c cope/1219d cope/1219e; do git show "origin/$b:evidence/p13-1218/cope-${b#cope/}.md" | rg -n -i 'job [0-9]+|auditor|fresh session'; done`.

Exact run-record check: `rg -n -i 'cope-1219|Card:|branch|VERDICT' fleetwork/runs/{4113,4115,4118,4120,4126}/output.log`, run from the hall-monitor home directory. The checked directories are `fleetwork/runs/4113`, `fleetwork/runs/4115`, `fleetwork/runs/4118`, `fleetwork/runs/4120`, and `fleetwork/runs/4126`.
