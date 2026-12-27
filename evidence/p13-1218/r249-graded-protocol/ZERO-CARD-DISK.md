# Zero-card disk evidence

- Lock-write error: `zsh:1: write failed: disk quota exceeded` while opening `<HOME>/gpu.lock.1` in append mode.
- Home filesystem report: `/dev/mapper/ubuntu--vg-ubuntu--lv  1.5T  702G  771G  48% /`.
- Mount report: `/dev/mapper/ubuntu--vg-ubuntu--lv / ext4 rw,relatime 0 0`.
- Per-user quota report: `zsh:1: command not found: quota`; `getquota` was also unavailable. The mount report shows no `usrquota` option.
- Home size: `618G <HOME>`.
- Five largest children: `.cache` 161G, `models` 180G, `hf-qwen38` 81G, `qwen38` 23G, `phi4-spec` 15G.
- These are this lane's accumulated worktrees and model copies. The quota itself is left to the operator; no host state outside the lane paths was changed.
- The mutual-exclusion lock is relocated to `/var/tmp/gpu.lock.1` with the same file-lock protocol and holder checks.
