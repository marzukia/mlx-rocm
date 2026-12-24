# R23 prefill dispatch ruler authorisation

SOURCE: Cloudy fleet say `https://<DOMAIN>/h/m/24l_TXP86RlE`, received 2026-12-21 10:26Z; R21 accepted and R23 authorised.

R21 is accepted. The prefill-shape dispatch floor is `NOT_MEASURED_IN_RECORD`; the decode-shaped 11.77 us/call and R17's 8.60 ms price are context only. The 13.567605 ms reference-gap value remains a ceiling, not a saving.

R23 authorises one instrumented build and a card-capped ruler run. The instrument stamps host time at `gpu::eval` entry and `CommandEncoder::launch_kernel`, with no device sync. The same session must contain an uninstrumented control arm inside the current flag-off band, an instrumented wall beside it, the instrument cost delta, own-counter dispatch counts, median/p95/max inter-dispatch host intervals, per-run files, a manifest, route presence, and driver-emitted phase START/DONE stamps.

The pre-registered member read uses `E = 1888 - 1155 = 733` excess calls. Member price is `E` times the measured median prefill host interval. It is eligible for authorisation only when the product is at least 8 ms and below the 13.567605 ms pool ceiling. A product below 8 ms is `PRICED_SHORT`; no build or negotiation follows, and R22 becomes the priority. R22 otherwise remains queued with no card and uses banked FLOPs and launch counts only, without block-count scaling.

IMPLEMENTATION PRE-REGISTRATION: the control band is the banked R20b flag-off control-median range 145.88399301283062–147.79853983782232 ms. The same-work count range is the banked raw-row range 1887–1894 launches. The driver cap is 240 s. These values are fixed before the R23 result is read.

ATTEMPT 1: build START 2026-12-21 10:34Z stopped in 1 s on a `/tmp` disk-quota error because the build had no `TMPDIR=/var/tmp`; no GPU run occurred. The failed bank remains at remote `<HOME>/r23-prefill-attempt1/`.

CLOUDY ANALYSIS CORRECTIONS AT 10:35:05Z: instrument self-cost must be printed per population and deducted from each raw floor. A self-cost greater than half the raw interval makes that floor `PROVISIONAL`. Eval-call and kernel-launch populations must be reported separately. The launch excess is `launch_count - 1155`; the eval price uses the same-pass eval-only excess `eval_count - launch_count`, with no reference eval count claimed. Both prices are reported and the smaller is supplied to Cloudy; the terminal issues no member verdict and no anchor percentage. Source: `https://<DOMAIN>/h/m/pju0FqZKA3O4`.

ATTEMPT 2: a fresh-worktree cold build was stopped at 157 s while still compiling CPU objects; no GPU run occurred. The abort record remains at remote `<HOME>/r23-prefill-attempt2/`.

ATTEMPT 3: reuse the existing Thebox build tree at `<HOME>/r162-window` for an incremental instrumented build. The source head remains 4b7792718429bc4ef74401b2fe5d59f95b37df39; the original source is restored after the build bank is captured.
