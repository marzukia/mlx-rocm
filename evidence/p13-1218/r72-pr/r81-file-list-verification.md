# R81 corrections file-list verification

SOURCE_COMMIT=ae51cb4ea3e96e516b50a6839d405d10bea2a62c. RESTAMP_COMMIT=f82050137623074734f6ed5049efe6ff39921e89. Each count below is the output of `git ls-files -- <path> | wc -l` at the current candidate head. `numstat` is the corresponding commit diff count. The lists preserve the file-level verification requested by Cloudy.

SOURCE_COMMIT changed_file_count=19; ls_files_count_sum=19. Every changed path is tracked exactly once.

- GATE-CHANGELOG.md: ls_files=1; numstat=4 additions, 2 deletions.
- evidence/EVIDENCE-INDEX.md: ls_files=1; numstat=4 additions, 3 deletions.
- evidence/EVIDENCE-MANIFEST.md: ls_files=1; numstat=17 additions, 10 deletions.
- evidence/p13-1218/cope-1220j.md: ls_files=1; numstat=175 additions, 0 deletions.
- evidence/p13-1218/r72-pr/EVIDENCE-MANIFEST.md: ls_files=1; numstat=5 additions, 3 deletions.
- evidence/p13-1218/r72-pr/MANIFEST.md: ls_files=1; numstat=4 additions, 2 deletions.
- evidence/p13-1218/r72-pr/cloudy-verdict-card.md: ls_files=1; numstat=10 additions, 5 deletions.
- evidence/p13-1218/r72-pr/crash-populations.md: ls_files=1; numstat=36 additions, 0 deletions.
- evidence/p13-1218/r72-pr/pr-body.md: ls_files=1; numstat=28 additions, 24 deletions.
- evidence/p13-1218/r79-attempt1/EVIDENCE-MANIFEST.md: ls_files=1; numstat=2 additions, 2 deletions.
- evidence/p13-1218/r79-attempt1/MANIFEST.md: ls_files=1; numstat=1 addition, 1 deletion.
- evidence/p13-1218/r79-attempt1/terminal.md: ls_files=1; numstat=2 additions, 0 deletions.
- evidence/p13-1218/r80-attempt1/EVIDENCE-MANIFEST.md: ls_files=1; numstat=2 additions, 3 deletions.
- evidence/p13-1218/r80-attempt1/MANIFEST.md: ls_files=1; numstat=1 addition, 2 deletions.
- evidence/p13-1218/r80-attempt1/r80_analyze.py: ls_files=1; numstat=165 additions, 30 deletions.
- evidence/p13-1218/r82-zero-card/EVIDENCE-MANIFEST.md: ls_files=1; numstat=9 additions, 0 deletions.
- evidence/p13-1218/r82-zero-card/MANIFEST.md: ls_files=1; numstat=9 additions, 0 deletions.
- evidence/p13-1218/r82-zero-card/price.json: ls_files=1; numstat=21 additions, 0 deletions.
- evidence/p13-1218/r82-zero-card/terminal.md: ls_files=1; numstat=30 additions, 0 deletions at SOURCE_COMMIT; later R82 ruling corrections are separate content commits.

RESTAMP_COMMIT changed_file_count=5; ls_files_count_sum=5. Every changed path is tracked exactly once.

- evidence/EVIDENCE-INDEX.md: ls_files=1; numstat=1 addition, 1 deletion.
- evidence/EVIDENCE-MANIFEST.md: ls_files=1; numstat=3 additions, 3 deletions.
- evidence/p13-1218/r72-pr/EVIDENCE-MANIFEST.md: ls_files=1; numstat=2 additions, 2 deletions.
- evidence/p13-1218/r72-pr/MANIFEST.md: ls_files=1; numstat=1 addition, 1 deletion.
- evidence/p13-1218/r72-pr/pr-body.md: ls_files=1; numstat=1 addition, 1 deletion.
