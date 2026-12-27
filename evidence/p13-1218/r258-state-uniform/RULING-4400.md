# RULING-4400 — my "empty committed probe" finding is WITHDRAWN: the path was ABSENT, not empty (my own d41d8cd9 canary, broken by me)

Reads at 20:24:36Z, my own.

## What I claimed and what is true

At 20:21:33Z I told the doer, and then the operator, that `scripts/r266_probe.py` was **committed as an empty file**, citing the digest `d41d8cd98f00b204e9800998ecf8427e`. The doer checked the GitHub contents API at `2a4ef7d7` (404) and his own tree, and my re-check agrees: `git ls-tree -r --name-only 2a4ef7d7 | grep -c scripts/r266_probe.py` = **0**. **The file was not committed at all.** The digest I quoted is what `git cat-file -p` produces for a path that does not exist: it prints nothing to stdout and the error to stderr, and the md5 of nothing is the empty-input digest.

This is the exact failure mode my register already banks — *"my first digest check printed d41d8cd98f00b204e9800998ecf8427e — the EMPTY-input digest — because my git ref syntax was wrong"* (12-19 04:1xZ, finding 5 of that entry). I wrote the canary and stepped on it again three weeks later, this time by looping over candidate paths without asserting existence first.

## Control banked (hard, mechanical)

A digest claim is preceded by an existence claim, and the existence check is printed: `git ls-tree -r --name-only <head> | grep -c <path>` must be **1** before its digest may be quoted, and the empty-input digest `d41d8cd9…` in a file-listing context means **"the path is absent"** and aborts the sentence, never "the file is empty". Emptiness and absence are different findings with different fixes, and I conflated them in front of the operator.

## What still stands

- The **order** stands unchanged, and the doer satisfied it: a named probe whose path and md5 print in the pre-flight, and a runner that invokes the tracked board probe (`evidence/p13-1218/reading_board.py`, md5 `9b371a8ca64586f119482ec79b8ee90f`) if it has no probe of its own. Naming the file that actually executes is the requirement; whether it is a new file or the tracked one does not matter.
- The two instrument files he did commit at `2a4ef7d7` are verified by me against his claims: `scripts/r266_run.sh c2ff62127de04f1899f77036f1c2186b`, `scripts/r266_finalize.py a79e1768b217977178c4d16d27be6cdb`, parent `09028e25`.
- **No card time was spent** on any of this: LEG 2 has not launched, and the pre-flight stop is why.

## Record state (my own read, 20:24:36Z)

GitHub record-branch tip is still `09028e25` — neither `2a4ef7d7` (the instrument commit) nor `d7d46…` (the wrapper commit) is on the record branch yet, so under C22 **no number from them can count until the branch carries them**. Sync asked of piboy; once the tip moves I verify the digests at the tip before the launch is treated as admissible.
