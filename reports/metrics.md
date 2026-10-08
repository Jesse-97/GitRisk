# Merge conflict model metrics

Time split on `commit_date`: oldest 80% train, newest 20% test.

| split | merges | from | to | conflict rate |
|---|---|---|---|---|
| train | 2400 | 2023-11-02 | 2026-03-09 | 0.107 |
| test | 600 | 2026-03-09 | 2026-10-06 | 0.110 |

FULL (18): days_since_divergence, files_changed_1, files_changed_2, lines_added_1, lines_added_2, lines_deleted_1, lines_deleted_2, commits_1, commits_2, authors_1, authors_2, n_overlap_files, n_overlap_dirs, min_hunk_distance, n_overlapping_hunks, hist_max_past_conflicts, hist_sum_past_conflicts, hist_max_conflict_rate

EARLY: FULL minus min_hunk_distance, n_overlapping_hunks

Rules (`rule_*`) have no score, so their PR-AUC is computed from the binary prediction. Precision, recall, F1 and the confusion counts use threshold 0.5.

| model | PR-AUC | precision | recall | F1 | tp | fp | fn | tn |
|---|---|---|---|---|---|---|---|---|
| rule_files | 0.162 | 0.162 | 1.000 | 0.278 | 66 | 342 | 0 | 192 |
| rule_hunks | 0.600 | 0.607 | 0.985 | 0.751 | 65 | 42 | 1 | 492 |
| logreg_full | 0.378 | 0.278 | 0.788 | 0.411 | 52 | 135 | 14 | 399 |
| lgbm_full | 0.866 | 0.698 | 0.909 | 0.789 | 60 | 26 | 6 | 508 |
| lgbm_early | 0.395 | 0.312 | 0.364 | 0.336 | 24 | 53 | 42 | 481 |
