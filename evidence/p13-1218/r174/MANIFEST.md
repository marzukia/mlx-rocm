# r174 evidence manifest; md5 checks are in MD5SUMS

01698acfad4df98a1137376d4d807f66  admission/logs/candidate.env
fa007d2dec84c7b09dcdbb3304dc18cf  admission/logs/candidate.normalized.env
2152762331b1897993f71de4c7351090  admission/logs/control.env
5707e69986f08d231c70bf9d0afcf07b  admission/logs/control.log
fa007d2dec84c7b09dcdbb3304dc18cf  admission/logs/control.normalized.env
d41d8cd98f00b204e9800998ecf8427e  admission/logs/env.diff
e0331e23afb750c1f0f4d7b437191890  admission/raw/control/phi4-mini-unprofiled.json
e0331e23afb750c1f0f4d7b437191890  admission/results/control.json
897316929176464ebc9ad085f31e7284  admission/results/control.rc
8679fa95c2b1418e1973a89421b55040  admission/session.env
1676174e0f4e4428ffcc2376c72f8b10  admission/session.log
# R176 2026-12-22 DATED_RAW_POINTER regime=AGENT_HOME_IDENTIFIER_SCRUB pointer=../r176-20261222/raw-pointers.json
ddb75b7eb53558ca7249313a14dbdae8  ../r176-20261222/payload/attempt1/build.env
# R176 2026-12-22 DATED_RAW_POINTER regime=AGENT_HOME_IDENTIFIER_SCRUB pointer=../r176-20261222/raw-pointers.json
dc509fcca099385645788b19fbbb97b9  ../r176-20261222/payload/attempt1/build.log
# R176 2026-12-22 DATED_RAW_POINTER regime=STAMP_DRIFT_IDENTICAL_BYTES pointer=../r176-20261222/raw-pointers.json
48ec4f6976d20e09664f1508e3055a16  ../r176-20261222/payload/attempt1/terminal.md
# R176 2026-12-22 TRACKED_SIBLING regime=AGENT_HOME_IDENTIFIER_SCRUB source=../r174-admission/build.env
008de06e5a445167d7e01c3f420560bd  ../r174-admission/build.env
# R176 2026-12-22 TRACKED_SIBLING regime=AGENT_HOME_IDENTIFIER_SCRUB source=../r174-admission/build/build.log
d29c4dda6abed1e68b1b589c5595179d  ../r174-admission/build/build.log
# R176 2026-12-22 TRACKED_SIBLING regime=STAMP_DRIFT_IDENTICAL_BYTES source=../r174-admission/build/terminal.md
1924a365eaa96f24be184e50f7573451  ../r174-admission/build/terminal.md
8caf425116bdd0b1fedda9f278af96bc  identifier-scan.txt
d81999c6d02169e9b7dc8050fdd77188  scrub-manifest.json
# R176 NOTE 2026-12-22: attempt-1 entries use dated raw pointers in r176-20261222; attempt-2 entries use tracked siblings in r174-admission. The ignored build/ paths remain preserved in Git history and in the R175 audit.
