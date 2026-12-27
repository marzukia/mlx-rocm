# R426 stripped-head preparation and board

- Preparation PASS: before the strip, the PR diff had 5,025 files, 4,039,445 additions, and 2,785 deletions. The stripped branch has 47 files, 9,357 additions, and 2,785 deletions. The ordered path allowlist passes and every ordered dropped path is absent. BEFORE-FILES.json and AFTER-FILES.json preserve both file lists.
- Stripped branch candidate/r72-pruned-v3-pr is fc11ae4bfe0fade56bf84dca5f863659d9944df7 on GitHub and the bare mirror. Its fresh build completed in 178 seconds with config, symbol, dependency, and import gates PASS. Wheel MD5 is cd97cbb0ff0522c7c9981133effd04ba.
- Board terminal: RECORD_EVENT. The stripped wheel differs from the accepted PR wheel 30e465268d539206082cfb8a48d07702. Five faces are outside their accepted 3-SEM bands: phi4-mini, llama31-8b, qwen35-4b, llama32-3b, and mistral-7b. gemma-4-e4b and nemotron-e4b are inside. All seven board processes returned rc=0 and the phi4 output gate passed.
- PR #14 head is not moved. It remains 2614117e101a6b4689c145fd4ba2f52808802af5. No merge was performed. Cloudy must re-price the digest and moved faces before the pull request moves.
- See PREP.json, BAND-CHECK.json, build/build-session.env, and board/r426-board-output/raw/ for the complete provenance and raw walls.
