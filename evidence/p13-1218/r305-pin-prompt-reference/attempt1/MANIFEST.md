# R305 attempt 1 manifest

- `terminal.md`: exact zero-card digest, lock, GPU, read, and gate commands/outputs; RULING-4447 and RULING-4444 section 4 results.
- `prompt-ids.json`: the 1005 raw chat=True prompt ids from the preserved R296 dry prompt; no absolute paths.
- `gpu/client.log`: path-scrubbed reference client output.
- `gpu/session.log`: path-scrubbed server/client session output.
- `gpu/result.json`: path-scrubbed generation result and request provenance.
- `gpu/provenance.json`: path-scrubbed model/server provenance.
- `gpu/terminal.md`: path-scrubbed remote finalizer summary.
- `gpu/r296_client.py`: the wrapper that supplied the preserved raw prompt ids to the R296 client.
- `MD5SUMS`: checksums for every tracked attempt file except the checksum file itself.

Raw unscrubbed output remains on the GPU box at `/var/tmp/r305-attempt1-20261224`.
