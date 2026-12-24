# R306 origin/main merged onto the PR #14 head (git-only act)

Order: merge origin/main into candidate/r72-packed-read-v2-pr at ec9afe467a, resolve the single
GATE-CHANGELOG.md conflict by keeping both sides' entries, push the PR branch, print the three
acceptance proofs, confirm CI started on the new head, identifier hit count on the merged tree.
Scope limits honoured: no card work, no rebuild, no measurement, no merge of the pull request,
no deploy, no new PR, vLLM untouched. Nothing under evidence/ was removed or moved on the PR
branch (the decision on that is the operator's, pending).

START 2026-12-24T10:21:46Z (UTC)
DONE 2026-12-24T10:41:00Z (UTC)

## Heads

    pre-merge head  ec9afe467ae670fef79f32ec77b04b861336b49a  (candidate/r72-packed-read-v2-pr)
    new head        2614117e101a6b4689c145fd4ba2f52808802af5  (candidate/r72-packed-read-v2-pr)
    base            main @ b5251cb7736bb3e554ecbe60f8df6ca7377ef0d1
    merge base      49898b4e1a185f6b8d4cb999577532cb79140dc1
    parents of new  ec9afe467ae670fef79f32ec77b04b861336b49a, b5251cb7736bb3e554ecbe60f8df6ca7377ef0d1

## Resolution of the one conflict

`git merge origin/main` conflicted in exactly one path: GATE-CHANGELOG.md. harness/run.py
auto-merged clean, so the merge was not aborted.

The hunk shape: our side contributed the v1.13 down to v1.10 sections; main's side contributed
0 lines inside the hunk, because main's decode-parity section (## v1.9, added whole by
b5251cb7) already sits in our tree immediately after that hunk and the merge aligned it as
common content. Keeping both sides therefore meant deleting only the three conflict-marker
lines: our side entries first, main's decode-parity v1.9 entries following.

Verified: every one of the 10 lines main added to GATE-CHANGELOG.md in b5251cb7 is present in
the resolved file (MISSING_FROM_RESOLVED: 0). The resolved file equals our side's file byte for
byte, so no line was reworded, deleted or invented. The two lines our side has and main does
not (one banked findings link, one changelog sweep row) were removed on our own branch by an
earlier scrub commit (2e87d916), not by this merge; they predate b5251cb7 and are unchanged in
that decision.

The merge produced no content change anywhere in the tree: git diff ec9afe467a HEAD is empty,
including evidence/ (0 paths).

## Acceptance proof (a) library source untouched

    $ git diff ec9afe467ae670fef79f32ec77b04b861336b49a HEAD -- mlx python
    (no output, 0 bytes)

## Acceptance proof (b) top-level path histogram (branch vs main, after the push)

    4971 evidence
      32 harness
      11 mlx
       4 lane
       3 scripts
       1 docs
       1 GATE-CHANGELOG.md
       1 .gitignore
       1 python

## Acceptance proof (c) pull request 14 state

Before the merge (as reported by the requester): CONFLICTING / DIRTY.
After the push:

    base              main @ b5251cb7736bb3e554ecbe60f8df6ca7377ef0d1
    head              candidate/r72-packed-read-v2-pr @ 2614117e101a6b4689c145fd4ba2f52808802af5
    state             OPEN
    mergeable         MERGEABLE (REST: true)
    mergeStateStatus  BLOCKED (REST mergeable_state: blocked)
    combined commit status  pending
    check-runs        9 total, all completed: 4 skipped (matrix excludes), 5 success

Read as asked: not CONFLICTING, not DIRTY. The literal BEHIND or CLEAN value did not appear
while this bank was written; the value on the wire was BLOCKED. Recorded as observed.

## CI on the new head

    workflow run id   51565558310  ("Build and Test", event pull_request, created 2026-12-24T10:27:33Z)
    state at the moment this bank was written: completed / success
    (Check Lint 159371191094 completed success; the four build/sanitizer jobs completed success;
     four matrix legs completed skipped)

CI started on the new head. No verdict is claimed here about what it says.

## Identifier check on the merged tree

    tracked files scanned: 6111 (content and file names)
    HIT_COUNT: 3   content hits: 3   file-name hits: 0
    affected files: mlx/distributed/jaccl/lib/README.md (2), mlx/distributed/jaccl/lib/examples/minimal_cfg.cpp (1)
    same two files at ec9afe467a: 3 hits; at origin/main: 3 hits

The count is unchanged by this merge (the tree is identical to the pre-merge tree).

## Gates run in this act

    ruff check            on 154 tracked python files outside evidence/: 930 errors
    ruff format --check   on the same set: 29 files would be reformatted, 125 already formatted
    targeted tests        python/tests: test_fast_sdpa, test_fast_gated_delta, test_quantized
                          (cpu-device build, no rebuild performed): ran 79, errors 59, skipped 20
                          cause: python/tests/mlx_tests.py calls a helper name that the tracked
                          tree defines nowhere; that shape is identical at ec9afe467a, at HEAD
                          and at origin/main (calls=2, defs=0 at all three refs)

## RAW LOG

START 2026-12-24T10:21:46Z (UTC)
STEP 0  remote refs at start

$ git ls-remote origin refs/heads/candidate/r72-packed-read-v2-pr refs/heads/main refs/heads/candidate/r242-repeat-control
771549421a3ee1bd8cf5f12489ea99ece41a7681	refs/heads/candidate/r242-repeat-control
2614117e101a6b4689c145fd4ba2f52808802af5	refs/heads/candidate/r72-packed-read-v2-pr
b5251cb7736bb3e554ecbe60f8df6ca7377ef0d1	refs/heads/main
STEP 1  checkout candidate/r72-packed-read-v2-pr at ec9afe467a

$ git rev-parse ec9afe467ae670fef79f32ec77b04b861336b49a
ec9afe467ae670fef79f32ec77b04b861336b49a
checkout result at step 1: git rev-parse HEAD printed ec9afe467ae670fef79f32ec77b04b861336b49a (match, merge not yet run)

$ git status --porcelain | wc -l
0

$ git merge-base ec9afe467ae670fef79f32ec77b04b861336b49a origin/main
49898b4e1a185f6b8d4cb999577532cb79140dc1

$ git log --oneline ec9afe467ae670fef79f32ec77b04b861336b49a..origin/main
b5251cb7 decode parity (op order 12-14): the decode lever + the shared MTP module + the MTP legs (#12)
STEP 2  git merge origin/main
$ git merge origin/main
Auto-merging GATE-CHANGELOG.md
CONFLICT (content): Merge conflict in GATE-CHANGELOG.md
Auto-merging harness/run.py
Automatic merge failed; fix conflicts and then commit the result.

$ git diff --name-only --diff-filter=U
GATE-CHANGELOG.md
conflict path list (verbatim): exactly one path, GATE-CHANGELOG.md; harness/run.py auto-merged
STEP 2b  conflict shape

$ grep -c -E '^(<<<<<<<|=======|>>>>>>>)' /tmp/4383-conflicted.md
3

$ grep -n -E '^(<<<<<<<|=======|>>>>>>>)' /tmp/4383-conflicted.md
5:<<<<<<< HEAD
107:=======
108:>>>>>>> origin/main
theirs-side block of that hunk is 0 lines; main v1.9 block follows the hunk as common content
STEP 2c  resolution verification (ours-first union)
$ wc -l /tmp/4383-ours.md /tmp/4383-theirs.md /tmp/4383-base.md /tmp/4383-resolved.md
   491 /tmp/4383-ours.md
   169 /tmp/4383-theirs.md
   160 /tmp/4383-base.md
   491 /tmp/4383-resolved.md

$ diff /tmp/4383-ours.md /tmp/4383-resolved.md
IDENTICAL_TO_OURS

MAIN_ADDED_LINES: 10
PRESENT_IN_RESOLVED: 10
MISSING_FROM_RESOLVED: 0
resolution: conflict markers removed, our side entries kept first, main decode-parity v1.9 entries follow; no rewording, no deletion, no invented text
STEP 4  merge commit and push

$ git log -1 --format='%H parents=%p %s' 2614117e101a6b4689c145fd4ba2f52808802af5
2614117e101a6b4689c145fd4ba2f52808802af5 parents=ec9afe46 b5251cb7 Merge remote-tracking branch 'origin/main' into candidate/r72-packed-read-v2-pr

$ git show -s --format=%B 2614117e101a6b4689c145fd4ba2f52808802af5
Merge remote-tracking branch 'origin/main' into candidate/r72-packed-read-v2-pr

Conflict resolution: GATE-CHANGELOG.md kept both sides - our side entries first, then main decode-parity v1.9 section.

$ git push origin candidate/r72-packed-read-v2-pr:candidate/r72-packed-read-v2-pr
To https://github.com/marzukia/mlx-rocm.git
   ec9afe46..2614117e  candidate/r72-packed-read-v2-pr -> candidate/r72-packed-read-v2-pr
STEP 5a  git diff ec9afe467ae670fef79f32ec77b04b861336b49a HEAD -- mlx python

$ git diff ec9afe467ae670fef79f32ec77b04b861336b49a HEAD -- mlx python

$ git diff ec9afe467ae670fef79f32ec77b04b861336b49a HEAD -- mlx python | wc -c
0
STEP 5a whole-tree (informational):

$ git diff --stat ec9afe467ae670fef79f32ec77b04b861336b49a HEAD
STEP 5b  top-level path histogram

$ git diff --name-only origin/main...HEAD | awk -F/ '{print $1}' | sort | uniq -c
      1 docs
   4971 evidence
      1 GATE-CHANGELOG.md
      1 .gitignore
     32 harness
      4 lane
     11 mlx
      1 python
      3 scripts
STEP 5c  pull request 14 state, REST

$ curl -sS -H "Authorization: Bearer $GH_TOKEN" https://api.github.com/repos/marzukia/mlx-rocm/pulls/14 | python3 -c "import json,sys;d=json.load(sys.stdin);print('number:',d['number'],'state:',d['state']);print('base:',d['base']['ref'],d['base']['sha']);print('head:',d['head']['ref'],d['head']['sha']);print('mergeable:',d['mergeable']);print('mergeable_state:',d['mergeable_state'])"
number: 14 state: open
base: main b5251cb7736bb3e554ecbe60f8df6ca7377ef0d1
head: candidate/r72-packed-read-v2-pr 2614117e101a6b4689c145fd4ba2f52808802af5
mergeable: True
mergeable_state: blocked
STEP 5c  pull request 14 state, GraphQL

$ curl -sS -X POST -H "Authorization: Bearer $GH_TOKEN" -H 'Content-Type: application/json' -d '{"query":"query { repository(owner:\"marzukia\", name:\"mlx-rocm\") { pullRequest(number:14) { baseRef { name } headRef { name } headRefOid mergeable mergeStateStatus state } } }"}' https://api.github.com/graphql
{"data":{"repository":{"pullRequest":{"baseRef":{"name":"main"},"headRef":{"name":"candidate/r72-packed-read-v2-pr"},"headRefOid":"2614117e101a6b4689c145fd4ba2f52808802af5","mergeable":"MERGEABLE","mergeStateStatus":"BLOCKED","state":"OPEN"}}}}
STEP 6  CI on the new head

$ curl -sS -H "Authorization: Bearer $GH_TOKEN" 'https://api.github.com/repos/marzukia/mlx-rocm/actions/runs?head_sha=2614117e101a6b4689c145fd4ba2f52808802af5&per_page=10' | python3 -c "import json,sys;d=json.load(sys.stdin);print('total',d['total_count']);[print(r['id'],r['name'],r['status'],r['conclusion'],r['event'],r['head_sha'][:8],r['created_at']) for r in d['workflow_runs']]"
total 1
51565558310 Build and Test completed success pull_request 2614117e 2026-12-24T10:27:33Z
STEP 7  identifier scan on the merged tree (tracked files, content and names)

$ git ls-files | wc -l
6111
TRACKED_FILES: 6111
HIT_COUNT: 3 CONTENT_HITS: 3 NAME_HITS: 0
  FILE: mlx/distributed/jaccl/lib/README.md HITS: 2
  FILE: mlx/distributed/jaccl/lib/examples/minimal_cfg.cpp HITS: 1

$ python3 -c "import subprocess,importlib.util;spec=importlib.util.spec_from_file_location('sc','/tmp/4383-scan.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);t=['mlx/distributed/jaccl/lib/README.md','mlx/distributed/jaccl/lib/examples/minimal_cfg.cpp'];[print('%s hit_count=%d'%(r[:20],sum(len(p.findall(subprocess.run(['git','show','%s:%s'%(r,x)],capture_output=True).stdout.decode('utf-8','replace')) for p in m.PATTERNS.values()) for x in t)) for r in ['HEAD','ec9afe467ae670fef79f32ec77b04b861336b49a','origin/main']]"
  File "<string>", line 1
    import subprocess,importlib.util;spec=importlib.util.spec_from_file_location('sc','/tmp/4383-scan.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);t=['mlx/distributed/jaccl/lib/README.md','mlx/distributed/jaccl/lib/examples/minimal_cfg.cpp'];[print('%s hit_count=%d'%(r[:20],sum(len(p.findall(subprocess.run(['git','show','%s:%s'%(r,x)],capture_output=True).stdout.decode('utf-8','replace')) for p in m.PATTERNS.values()) for x in t)) for r in ['HEAD','ec9afe467ae670fef79f32ec77b04b861336b49a','origin/main']]
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        ^
SyntaxError: closing parenthesis ']' does not match opening parenthesis '('
GATES

$ git ls-files '*.py' | grep -v '^evidence/' | wc -l
154

$ git ls-files '*.py' | grep -v '^evidence/' | xargs ruff check 2>&1 | tail -2
Found 930 errors.
[*] 338 fixable with `--fix` (145 unsafe fixes available with `--fix --unsafe-fixes`).

$ git ls-files '*.py' | grep -v '^evidence/' | xargs ruff format --check 2>&1 | tail -1
29 files would be reformatted, 125 files already formatted

$ cd python/tests && PYTHONPATH=. /srv/fleetwork/tmp-qmlx/venv/bin/python -m unittest test_fast_sdpa test_fast_gated_delta test_quantized 2>&1 | tail -4
----------------------------------------------------------------------
Ran 79 tests in 0.009s

FAILED (errors=59, skipped=20)
gate note: the undefined test-helper name is present identically at HEAD, ec9afe467a and origin/main (0 definitions in the tracked tree at all three refs)

$ for ref in HEAD ec9afe467ae670fef79f32ec77b04b861336b49a origin/main; do printf '%s defs=' $ref; git show $ref:python/tests/mlx_tests.py | grep -c 'def _get_backend_skip_tests'; done
HEAD defs=0
ec9afe467ae670fef79f32ec77b04b861336b49a defs=0
origin/main defs=0

$ for ref in HEAD ec9afe467ae670fef79f32ec77b04b861336b49a origin/main; do printf '%s calls=' $ref; git show $ref:python/tests/mlx_tests.py | grep -c '_get_backend_skip_tests('; done
HEAD calls=2
ec9afe467ae670fef79f32ec77b04b861336b49a calls=2
origin/main calls=2
HEADS
pre-merge head:  ec9afe467ae670fef79f32ec77b04b861336b49a
new head:        2614117e101a6b4689c145fd4ba2f52808802af5

STEP 7b  same scan restricted to those two vendored files, per ref
$ python3 /tmp/4383-hitcheck.py
HEAD hit_count=3
ec9afe467ae670fef79f32 hit_count=3
origin/main hit_count=3

RE-POLL  PR 14 state and CI state at exit
$ <graphql mergeable/mergeStateStatus>
{"data":{"repository":{"pullRequest":{"baseRef":{"name":"main"},"headRef":{"name":"candidate/r72-packed-read-v2-pr"},"headRefOid":"2614117e101a6b4689c145fd4ba2f52808802af5","mergeable":"MERGEABLE","mergeStateStatus":"BLOCKED","state":"OPEN"}}}}

$ <actions runs for head> 2614117e
total 1
51565558310 Build and Test completed success pull_request 2026-12-24T10:27:33Z
$ date -u
2026-12-24T10:39:27Z

STEP 5c-final  PR 14 state, re-poll
re-poll at 2026-12-24T10:40:42Z
base: main
head: candidate/r72-packed-read-v2-pr 2614117e101a6b4689c145fd4ba2f52808802af5
state: OPEN
mergeable: MERGEABLE
mergeStateStatus: BLOCKED
mergeable: True mergeable_state: blocked

$ <commit combined status>
combined state: pending
statuses: []

$ <check-runs for head>
total 9
159371565861 ${{ matrix.os }} (${{ matrix.toolkit }}, ${{ matrix.arch }}) completed skipped
159371565780 Test macOS (${{ matrix.toolkit }}) completed skipped
159371565215 Build Documentation completed skipped
159371564867 macOS (${{ matrix.macos-target }}, ${{ matrix.toolkit }}) completed skipped
159371562794 Linux Fedora (x86_64) completed success
159371562730 Linux Sanitizer Tests (UBSAN) completed success
159371562629 Linux Fedora (aarch64) completed success
159371562548 Linux Sanitizer Tests (ASAN) completed success
159371191094 Check Lint completed success
