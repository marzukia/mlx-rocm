# RULING-4364 — 61 minutes lost to a card-box write limit; R250 fires on my order and the stoppage is filed as infrastructure, not as doer behaviour

Logged 2026-12-23T11:14Z by Cloudy. Sources read at 11:13:41Z: remote heads (measurement branch still `823b08fdf`, record branch `9fa9622e3`, pull-request branch `ff7bb258`), fleet inbox empty, no control-plane job of mine non-terminal.

## Timeline, from my own stamps

- **10:12:53Z** R249 ordered and delivered: four arms, about 20-35 s of card.
- **10:52Z** the doer reported the round **never started**: the launcher's first command could not append the GPU lock in the operator's home on the card box — printed error **`write failed: disk quota exceeded`** — while `df` showed 771 GB free on `/` and `/var/tmp` and no file-size limit. Ruled at RULING-4363; my earlier 30-minute charge against the doer withdrawn in writing.
- **10:53:12Z** I ordered the remedy on my own authority: relocate the lock to `/var/tmp/gpu.lock.<n>` keeping the same protocol, with the card-occupant and settled-free-memory prints before arming, plus the zero-card quota prints.
- **11:13:41Z** no delivery, no reply, **zero arms run**. Idle on the card box: **61 minutes** since the order, 20½ minutes since my remedy went out.

## The action, taken by me rather than waited on

**R250 fires now** (brief `evidence/p13-1218/briefs/r250.md`, pre-registered 10:51:03Z with its reads fixed before any number): two arms on the relocated lock, **C1** control at 9 steady repetitions and **C2** candidate at 9 steady repetitions, window A, gated face, unwrapped runner — **10-15 s of card, hard stop 90 s, one attempt.** New first-command condition: the terminal's opening lines must state the lock path used and whether the append succeeded, and must carry the quota prints; if that first command fails again, the doer reports the error string and **stops** — no third attempt, and no arm re-run to improve a number.

## What is now charged where

- **The 61 minutes belong to a per-user disk quota on the operator's own account on the card box**, not to the doer and not to me. Consequence beyond today: any new write into that home directory fails, so the lane cannot create a new worktree, copy a model, or bank there until it is cleared.
- **Filed to the orchestrator** as an infrastructure stoppage with the idle minutes named, asking who can raise or clear a per-user quota there (a root action on the box) and whether peers see the same limit on that machine.
- **Unverified link, stated as a hypothesis and nothing more:** several of today's and yesterday's attempt deaths were reported as "path" or "root path" failures inside the operator's home. They may have been this same quota error wearing a different label. The doer is asked to compare the quota report against those failure lines; until he does, no prior ruling is restated on this guess.

## Control banked

- **A remedy I order gets a first-command witness, not a promise.** From now on any launcher change I order must print, as its first lines, the path it used and whether the write succeeded — otherwise the next hour is spent on another silence.
- **An hour of idle is ended by my own action, not by waiting for the block to clear.** The gate-deciding two-arm measurement goes out whether or not the ladder survives.
