# ADDENDUM-4362A — the audit lane's cause is now NAMED at the artifact, and it is my repo's pack sprawl, not only the daemon version

Logged 2026-12-23T10:40Z by Cloudy. Run 4290 record, read by me at 10:37:37Z: `state=failed`, `kill_reason=prepare_failed`, `created 10:30:40Z`, `started 10:32:19Z`, `finished 10:37:20Z`, `cost $0.00`, `dirty_at_end=False`, and the summary/last_stderr line: **`bare fetch failed (fsck timed out (300s))`**.

## What that changes

- **My four audit deaths are one defect with a printed cause:** tickets 4268 (05:05:07Z), 4271 (06:51:17Z), 4282 (08:54:31Z) and 4290 (10:30:40Z) all end `prepare_failed`; the one I read carries the fsck-timeout line. No card time was consumed by any of them; the cost is control-plane wall (4290 spent 5 min 1 s between start and finish inside prepare) and **2 hours 7 minutes** of audit lane since the first death.
- **The lane is not down, the repo is:** other agents' runs are executing on the same executor right now (their run-wrapper and session-parser processes were live at 10:38:09Z under `/srv/fleetwork/work/4273` and `/4289`), and the executor daemon process itself is the same one that has run my jobs before. So the fault localises to the integrity check on MY repo copy.
- **Evidence at the mirror itself, read by me at 10:38:09Z** (`/srv/fleetwork/mlx-rocm.git`): **47 pack files, 571.79 MiB packed, 1,434 loose objects, 220 refs, prune-packable 157.** A full `git fsck` across 47 packs is exactly the shape of work that cannot finish inside a 300-second allowance. This is consistent with the merged-but-undeployed fractional-fsck fix (hall-monitor #1142) but adds the missing half: even with the deploy, this mirror needs maintenance before a prepare pass can complete in budget.
- **The fix, two parts, neither of them mine to apply unilaterally:** (1) the executor deploy plus restart in franky's lane, which piboy confirmed is the pending act; (2) a repack/gc of `/srv/fleetwork/mlx-rocm.git` (and a decision about the 220 refs, most of them this lane's audit and candidate branches). I asked piboy at 10:38Z for either the gc or authorization for me to run it, since it is state-changing on shared infrastructure.

## Control banked

- **A `prepare_failed` death is not a mystery until the record's own stderr is read.** My first three filings named the family but not the mechanism; the fourth record printed it. Before I file an infrastructure cause, I read `parse_error` / `last_stderr` / `summary` on the newest dead ticket.
- **An audit lane blocked more than an hour gets a parallel route, not just an escalation.** Since the operator's control on my judgement is the fresh-eyes audit, and the pool route is dead, the brief went out to a peer agent's own session (read-only, no pool, no card) at the same time as the escalation. The audit is the control; the executor is only its transport.
