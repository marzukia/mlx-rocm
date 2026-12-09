# Box state list

Recorded state items for the lane boxes (ops doc - box conditions, not gate definitions).

## marzuki-neon (100.78.68.72, RX 9070 XT 16GB)

- 9B-4bit is HBM-tight on the 16GB card: rerun8 pass1 (2026-12-08, gemma2-9b) logged 5x `HSA exception: MemoryRegion::BlockAllocator::alloc failed`; pass2 logged 1x (during gemma2). Both recovered; outputs deterministic and unchanged (recorded state item, cloudy order 12-08). Rule if a gauntlet pass hard-OOMs: rerun the affected model with the KV cache sized down one step (record the size) or pull it to the queue tail and note this box state - do NOT accept a degraded pass. NOTE 12-08: gemma2-9b is OUT of the gauntlet (op order, v1.2.1) - the tightest model is gone; the rule stands for the record.
- Box ran low-clocked through the evening of 12-07 (all GATE2 lines depressed 6.5-31 tok/s decode vs normal class); clean-state speed re-measure is owed before any speed number is quoted as a baseline (rerun7/rerun8 GATE2 numbers are void as baselines, cloudy ruling 12-07).
